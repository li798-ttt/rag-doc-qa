"""
向量化模块

封装 sentence-transformers 嵌入模型，提供：
1. 中文优化的默认模型 (text2vec-large-chinese)
2. 异步批量嵌入（避免阻塞事件循环）
3. 基于内容 hash 的嵌入缓存，避免重复计算
"""

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from app.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


class EmbeddingService:
    """
    文本向量化服务

    使用 sentence-transformers 进行文本嵌入，通过 run_in_executor
    将同步的 CPU 密集型操作放入线程池执行，避免阻塞 FastAPI 事件循环。
    """

    def __init__(self) -> None:
        self._model: Any = None  # SentenceTransformer 实例，延迟加载
        self._dimension: int = 0
        self._cache: dict[str, list[float]] = {}  # hash → embedding 缓存
        self._cache_file = Path(settings.embedding_cache_dir) / "embedding_cache.json"

    @property
    def dimension(self) -> int:
        """返回嵌入向量的维度"""
        return self._dimension

    async def initialize(self) -> None:
        """
        延迟加载嵌入模型（首次使用时加载）。

        模型文件约 1.3GB，首次运行会自动下载到 embedding_cache_dir。
        国内用户可设置环境变量 HF_ENDPOINT=https://hf-mirror.com 加速。
        """
        if self._model is not None:
            return

        logger.info(f"正在加载嵌入模型: {settings.embedding_model_name}")

        try:
            from sentence_transformers import SentenceTransformer

            model = await asyncio.to_thread(
                SentenceTransformer,
                settings.embedding_model_name,
                cache_folder=settings.embedding_cache_dir,
                device=settings.embedding_device,
            )

            self._model = model
            # 获取向量维度
            test_embedding = await self.embed_query("测试文本")
            self._dimension = len(test_embedding)
            logger.info(
                f"嵌入模型加载完成: {settings.embedding_model_name} "
                f"(维度={self._dimension}, 设备={settings.embedding_device})"
            )

            # 恢复缓存
            self._load_cache()

        except Exception as e:
            logger.error(f"嵌入模型加载失败: {e}")
            logger.error(
                "如果是网络问题，请尝试设置环境变量: "
                "export HF_ENDPOINT=https://hf-mirror.com"
            )
            raise

    async def embed_documents(
        self,
        texts: list[str],
        batch_size: int = 32,
    ) -> list[list[float]]:
        """
        批量嵌入文档文本。

        Args:
            texts: 待向量化的文本列表
            batch_size: 批处理大小，避免 OOM

        Returns:
            向量列表，每个向量为 float 列表
        """
        if not self._model:
            await self.initialize()

        if not texts:
            return []

        # 检查缓存
        embeddings: list[list[float] | None] = [None] * len(texts)
        uncached_indices: list[int] = []
        uncached_texts: list[str] = []

        for i, text in enumerate(texts):
            text_hash = self._hash_text(text)
            if text_hash in self._cache:
                embeddings[i] = self._cache[text_hash]
            else:
                uncached_indices.append(i)
                uncached_texts.append(text)

        if uncached_texts:
            logger.debug(
                f"嵌入缓存命中: {len(texts) - len(uncached_texts)}/{len(texts)}"
            )

            # 分批次嵌入
            all_new_embeddings: list[list[float]] = []
            for start in range(0, len(uncached_texts), batch_size):
                batch = uncached_texts[start:start + batch_size]
                batch_embeddings = await asyncio.to_thread(
                    self._model.encode,  # type: ignore[union-attr]
                    batch,
                    batch_size=batch_size,
                    show_progress_bar=False,
                    normalize_embeddings=True,  # L2 归一化，适合 cosine 相似度
                )

                # 将 numpy array 转换为 Python list
                if isinstance(batch_embeddings, np.ndarray):
                    batch_embeddings = batch_embeddings.tolist()
                all_new_embeddings.extend(batch_embeddings)

            # 更新缓存和结果
            for idx, text, emb in zip(uncached_indices, uncached_texts, all_new_embeddings):
                text_hash = self._hash_text(text)
                self._cache[text_hash] = emb
                embeddings[idx] = emb

            # 持久化缓存
            self._save_cache()

        return embeddings  # type: ignore[return-value]

    async def embed_query(self, text: str) -> list[float]:
        """
        嵌入单个查询文本。

        Args:
            text: 查询文本

        Returns:
            查询向量
        """
        if not self._model:
            await self.initialize()

        # 查询文本也查缓存
        text_hash = self._hash_text(text)
        if text_hash in self._cache:
            return self._cache[text_hash]

        embedding = await asyncio.to_thread(
            self._model.encode,  # type: ignore[union-attr]
            text,
            normalize_embeddings=True,
        )

        if isinstance(embedding, np.ndarray):
            embedding = embedding.tolist()

        # 缓存查询向量
        self._cache[text_hash] = embedding
        return embedding

    async def health_check(self) -> bool:
        """验证嵌入服务是否正常工作"""
        try:
            if self._model is None:
                await self.initialize()
            embedding = await self.embed_query("健康检查")
            return len(embedding) > 0
        except Exception as e:
            logger.error(f"嵌入服务健康检查失败: {e}")
            return False

    @staticmethod
    def _hash_text(text: str) -> str:
        """对文本内容生成 MD5 hash，用于缓存键"""
        return hashlib.md5(text.encode("utf-8")).hexdigest()

    def _load_cache(self) -> None:
        """从磁盘加载嵌入缓存"""
        try:
            if self._cache_file.exists():
                with open(self._cache_file, "r", encoding="utf-8") as f:
                    self._cache = json.load(f)
                logger.info(f"嵌入缓存已加载: {len(self._cache)} 条记录")
        except Exception as e:
            logger.warning(f"加载嵌入缓存失败: {e}")
            self._cache = {}

    def _save_cache(self) -> None:
        """将嵌入缓存持久化到磁盘"""
        try:
            self._cache_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self._cache_file, "w", encoding="utf-8") as f:
                json.dump(self._cache, f, ensure_ascii=False)
        except Exception as e:
            logger.warning(f"保存嵌入缓存失败: {e}")
