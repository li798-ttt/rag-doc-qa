"""
检索器模块

在向量存储基础上实现高级检索策略：
1. 语义搜索：基于嵌入向量的相似度搜索
2. MMR (Max Marginal Relevance)：平衡结果的相关性和多样性
3. 可选的 Query 重写：优化短查询的召回率
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from app.config import settings
from app.utils.logger import get_logger

if TYPE_CHECKING:
    from app.core.embeddings import EmbeddingService
    from app.core.vector_store import VectorStoreService
    from app.core.llm_client import LLMClient

logger = get_logger(__name__)


class RetrieverService:
    """检索服务：封装语义搜索 + MMR 重排序 + 查询优化"""

    def __init__(
        self,
        vector_store: VectorStoreService,
        embedding_service: EmbeddingService,
        llm_client: LLMClient | None = None,
    ) -> None:
        self._vector_store = vector_store
        self._embedding_service = embedding_service
        self._llm_client = llm_client

    async def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        use_mmr: bool = True,
        use_query_rewrite: bool = True,
    ) -> list[dict[str, Any]]:
        """
        完整检索流程：可选Query重写 → 语义搜索 → MMR重排序 → 返回结果。

        Args:
            query: 用户原始查询
            top_k: 返回的文档块数量
            use_mmr: 是否使用 MMR 算法
            use_query_rewrite: 是否使用 LLM 改写查询

        Returns:
            检索结果列表，每项含 content, metadata, score 字段
        """
        top_k = top_k or settings.top_k
        rewritten_query: str | None = None

        # 步骤1：Query 重写（仅对短查询或模糊查询启用）
        if use_query_rewrite and self._llm_client and len(query) < 20:
            try:
                rewritten_query = await self._rewrite_query(query)
                logger.debug(f"Query 重写: '{query}' → '{rewritten_query}'")
            except Exception as e:
                logger.warning(f"Query 重写失败，使用原始查询: {e}")
                rewritten_query = query
        else:
            rewritten_query = query

        # 步骤2：嵌入查询向量
        query_embedding = await self._embedding_service.embed_query(rewritten_query)

        # 步骤3：语义搜索（取 top_k * 2 候选，为 MMR 留空间）
        fetch_k = top_k * 2 if use_mmr else top_k
        candidates = await self._vector_store.search(query_embedding, top_k=fetch_k)

        if not candidates:
            logger.warning(f"未检索到任何相关文档: query='{query}'")
            return []

        # 步骤4：MMR 重排序
        if use_mmr and len(candidates) > top_k:
            results = await self._mmr_rerank(
                query_embedding=query_embedding,
                candidates=candidates,
                top_k=top_k,
                lambda_param=settings.mmr_lambda,
            )
        else:
            results = candidates[:top_k]

        # 将 cosine distance 转换为相似度分数 (distance ≈ 1 - similarity)
        for doc in results:
            doc["score"] = round(1.0 - doc.get("distance", 0.0), 4)
            doc["rewritten_query"] = rewritten_query

        logger.info(
            f"检索完成: query='{query[:50]}...', "
            f"候选={len(candidates)}, 最终={len(results)}, "
            f"MMR={use_mmr}"
        )
        return results

    async def _rewrite_query(self, query: str) -> str:
        """
        使用 LLM 将用户的简短问题改写为更完整的检索查询。

        Args:
            query: 原始用户问题

        Returns:
            改写后的查询语句
        """
        if not self._llm_client:
            return query

        from app.core.prompt_templates import QUERY_REWRITE_PROMPT

        prompt = QUERY_REWRITE_PROMPT.format(question=query)
        from langchain_core.messages import HumanMessage
        rewritten = await self._llm_client.generate(
            messages=[HumanMessage(content=prompt)],
            temperature=0.1,
            max_tokens=100,
        )
        return rewritten.strip() or query

    async def _mmr_rerank(
        self,
        query_embedding: list[float],
        candidates: list[dict[str, Any]],
        top_k: int,
        lambda_param: float = 0.7,
    ) -> list[dict[str, Any]]:
        """
        MMR (Max Marginal Relevance) 重排序算法。

        同时考虑：
        - 相关性：结果与查询的相似度
        - 多样性：结果之间的差异度

        MMR = argmax [ λ * sim(d_i, Q) - (1-λ) * max sim(d_i, d_j 已选) ]

        Args:
            query_embedding: 查询嵌入向量
            candidates: 候选文档列表（需含 embedding）
            top_k: 最终返回数量
            lambda_param: 相关性与多样性的权重 (0-1)，越大越偏重相关性

        Returns:
            重排序后的 top_k 个结果
        """
        if len(candidates) <= top_k:
            return candidates

        # 从 ChromaDB 获取候选文档的 embedding
        candidate_embeddings: list[list[float]] = []
        for doc in candidates:
            # 需要通过 vector_store 重新获取 embedding
            # 此处使用简化的 distance-to-similarity 近似
            emb = await self._embedding_service.embed_query(doc["content"])
            candidate_embeddings.append(emb)

        query_vec = np.array(query_embedding)
        candidates_vec = np.array(candidate_embeddings)

        # 计算余弦相似度 (已归一化的向量，点积 = 余弦相似度)
        similarities = np.dot(candidates_vec, query_vec)

        selected_indices: list[int] = []
        remaining_indices = list(range(len(candidates)))

        for _ in range(min(top_k, len(candidates))):
            if not remaining_indices:
                break

            if not selected_indices:
                # 第一轮：直接选最相关的
                best_idx = int(np.argmax(similarities[remaining_indices]))
                selected_indices.append(remaining_indices.pop(best_idx))
            else:
                selected_vecs = candidates_vec[selected_indices]
                # 计算每个剩余候选与已选结果的最大相似度
                max_sim_to_selected = np.max(
                    np.dot(candidates_vec[remaining_indices], selected_vecs.T),
                    axis=1,
                )
                # MMR 分数
                mmr_scores = (
                    lambda_param * similarities[remaining_indices]
                    - (1 - lambda_param) * max_sim_to_selected
                )
                best_idx_in_remaining = int(np.argmax(mmr_scores))
                selected_indices.append(remaining_indices.pop(best_idx_in_remaining))

        return [candidates[i] for i in selected_indices]
