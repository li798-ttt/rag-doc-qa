"""
向量数据库操作模块

封装 ChromaDB 的 CRUD 操作，使用 PersistentClient 持久化存储。
所有写操作通过 asyncio.Lock 序列化，避免 DuckDB 并发写入冲突。
使用 cosine 相似度作为默认距离度量（适合中文文本检索）。
"""

import asyncio
from datetime import datetime
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_core.documents import Document

from app.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


class VectorStoreService:
    """ChromaDB 向量存储服务，封装文档的增删查操作"""

    def __init__(self, embedding_service: Any = None) -> None:
        """
        Args:
            embedding_service: EmbeddingService 实例，用于文档入库前的向量化
        """
        self._embedding_service = embedding_service
        self._client: chromadb.PersistentClient | None = None
        self._collection: chromadb.Collection | None = None
        self._lock: asyncio.Lock = asyncio.Lock()

    async def initialize(self) -> None:
        """初始化 ChromaDB 持久化客户端和集合"""
        self._client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True,
            ),
        )

        # 获取或创建集合，使用 cosine 距离度量
        self._collection = self._client.get_or_create_collection(
            name=settings.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        logger.info(
            f"ChromaDB 初始化完成: collection={settings.chroma_collection_name}, "
            f"distance=cosine, persist_dir={settings.chroma_persist_dir}"
        )

    async def add_documents(
        self,
        documents: list[Document],
        document_id: str,
    ) -> int:
        """
        将文档块添加到向量存储。

        流程：先对文档内容进行向量化，再将向量和元数据写入 ChromaDB。
        写操作受 asyncio.Lock 保护，保证并发安全。

        Args:
            documents: 已分块的 Document 列表
            document_id: 文档唯一标识符

        Returns:
            成功添加的 chunk 数量
        """
        if not documents:
            logger.warning("add_documents: 文档列表为空")
            return 0

        if not self._collection:
            await self.initialize()

        # 生成 chunk IDs（格式：document_id + 序号）
        chunk_ids: list[str] = []
        chunk_texts: list[str] = []
        chunk_metadatas: list[dict[str, Any]] = []

        for i, doc in enumerate(documents):
            chunk_ids.append(f"{document_id}_{i}")
            chunk_texts.append(doc.page_content)
            chunk_metadatas.append({
                **doc.metadata,
                "chunk_id": i,
                "created_at": datetime.now().isoformat(),
            })

        # 向量化文本（锁外操作，允许并发）
        embeddings: list[list[float]] = []
        if self._embedding_service:
            embeddings = await self._embedding_service.embed_documents(chunk_texts)
        else:
            logger.warning("未配置嵌入服务，使用空向量（仅用于测试）")
            dim = self._embedding_service.dimension or 512
            embeddings = [[0.0] * dim for _ in chunk_texts]

        # ChromaDB 写入（锁内操作，防止并发冲突）
        async with self._lock:
            try:
                self._collection.add(  # type: ignore[union-attr]
                    ids=chunk_ids,
                    embeddings=embeddings,
                    documents=chunk_texts,
                    metadatas=chunk_metadatas,
                )
                logger.info(
                    f"文档入库成功: document_id={document_id}, "
                    f"chunks={len(chunk_ids)}"
                )
            except Exception as e:
                logger.error(f"ChromaDB 写入失败: {e}")
                raise

        return len(chunk_ids)

    async def search(
        self,
        query_embedding: list[float],
        top_k: int | None = None,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        语义搜索：根据查询向量检索最相似的文档块。

        Args:
            query_embedding: 查询文本的嵌入向量
            top_k: 返回结果数量
            filter_metadata: 可选的元数据过滤条件

        Returns:
            搜索结果列表，每项包含 id, content, metadata, distance
        """
        if not self._collection:
            await self.initialize()

        top_k = top_k or settings.top_k

        # 构建 ChromaDB where 条件
        where_filter: dict[str, Any] | None = None
        if filter_metadata:
            where_filter = filter_metadata

        try:
            results = self._collection.query(  # type: ignore[union-attr]
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            logger.error(f"ChromaDB 查询失败: {e}")
            raise

        # 格式化返回结果
        formatted: list[dict[str, Any]] = []
        if results["ids"] and results["ids"][0]:
            for i, chunk_id in enumerate(results["ids"][0]):
                formatted.append({
                    "id": chunk_id,
                    "content": results["documents"][0][i] if results["documents"] else "",
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "distance": results["distances"][0][i] if results["distances"] else 0.0,
                })

        logger.debug(f"检索完成: 返回 {len(formatted)}/{top_k} 条结果")
        return formatted

    async def delete_document(self, document_id: str) -> int:
        """
        根据 document_id 删除该文档的所有关联 chunks。

        Args:
            document_id: 文档唯一标识符

        Returns:
            删除的 chunk 数量
        """
        if not self._collection:
            await self.initialize()

        async with self._lock:
            try:
                # 获取该文档的所有 chunk IDs
                existing = self._collection.get(  # type: ignore[union-attr]
                    where={"document_id": document_id},
                    include=["metadatas"],
                )

                chunk_ids = existing["ids"] if existing["ids"] else []
                count = len(chunk_ids)

                if count > 0:
                    self._collection.delete(ids=chunk_ids)  # type: ignore[union-attr]
                    logger.info(
                        f"文档删除成功: document_id={document_id}, "
                        f"删除 {count} 个 chunks"
                    )
                else:
                    logger.warning(f"未找到文档 document_id={document_id} 的 chunks")

                return count

            except Exception as e:
                logger.error(f"ChromaDB 删除失败: {e}")
                raise

    async def list_documents(self) -> list[dict[str, Any]]:
        """
        列出所有已索引的文档信息。

        Returns:
            文档列表，每项包含 document_id, filename, chunk_count, created_at
        """
        if not self._collection:
            await self.initialize()

        try:
            all_data = self._collection.get(include=["metadatas"])  # type: ignore[union-attr]
        except Exception as e:
            logger.error(f"获取文档列表失败: {e}")
            raise

        # 按 document_id 聚合统计
        doc_stats: dict[str, dict[str, Any]] = {}
        if all_data["metadatas"]:
            for meta in all_data["metadatas"]:
                doc_id = meta.get("document_id", "unknown")
                filename = meta.get("filename", "unknown")
                created_at = meta.get("created_at", "")

                if doc_id not in doc_stats:
                    doc_stats[doc_id] = {
                        "document_id": doc_id,
                        "filename": filename,
                        "chunk_count": 0,
                        "created_at": created_at,
                    }
                doc_stats[doc_id]["chunk_count"] += 1

        return list(doc_stats.values())

    async def document_count(self) -> int:
        """返回已索引的文档总数（按 document_id 去重）"""
        documents = await self.list_documents()
        return len(documents)

    async def total_chunk_count(self) -> int:
        """返回所有 chunks 的总数"""
        if not self._collection:
            await self.initialize()
        return self._collection.count()  # type: ignore[union-attr, no-any-return]
