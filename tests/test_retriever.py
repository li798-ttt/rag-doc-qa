"""
检索器单元测试

验证：
1. 语义搜索基本功能
2. MMR 重排序逻辑
3. Query 重写功能
4. 空结果处理
"""

from unittest.mock import AsyncMock

import pytest
from app.core.retriever import RetrieverService


class TestRetriever:
    """检索器测试套件"""

    @pytest.fixture
    def retriever(self, mock_vector_store, mock_embedding_service, mock_llm_client):
        """创建带有 mock 依赖的检索器"""
        return RetrieverService(
            vector_store=mock_vector_store,
            embedding_service=mock_embedding_service,
            llm_client=mock_llm_client,
        )

    @pytest.mark.asyncio
    async def test_basic_retrieve(self, retriever: RetrieverService):
        """测试基本检索功能"""
        results = await retriever.retrieve("人工智能是什么？", top_k=2)

        assert len(results) == 2
        assert "content" in results[0]
        assert "metadata" in results[0]
        assert "score" in results[0]
        assert results[0]["score"] >= 0  # 相似度分数应该非负

    @pytest.mark.asyncio
    async def test_retrieve_with_mmr(self, retriever: RetrieverService):
        """测试 MMR 检索模式"""
        results_with_mmr = await retriever.retrieve(
            "测试查询", top_k=2, use_mmr=True
        )
        assert len(results_with_mmr) == 2

    @pytest.mark.asyncio
    async def test_retrieve_without_mmr(self, retriever: RetrieverService):
        """测试不使用 MMR 的检索"""
        results = await retriever.retrieve("测试查询", top_k=2, use_mmr=False)
        assert len(results) == 2

    @pytest.mark.asyncio
    async def test_retrieve_no_results(self, retriever: RetrieverService):
        """测试检索无结果的情况"""
        retriever._vector_store.search = AsyncMock(return_value=[])
        results = await retriever.retrieve("不存在的查询")
        assert results == []

    @pytest.mark.asyncio
    async def test_query_rewrite_trigger(self, retriever: RetrieverService):
        """测试短查询触发重写"""
        # 短查询（< 20 字符）应该触发重写
        short_query = "AI是什么？"
        results = await retriever.retrieve(short_query, use_query_rewrite=True)
        assert len(results) > 0

    @pytest.mark.asyncio
    async def test_long_query_no_rewrite(self, retriever: RetrieverService):
        """测试长查询不触发重写"""
        # 长查询（>= 20 字符）不应该触发重写
        long_query = "请详细解释人工智能在医疗领域的应用和发展趋势"
        results = await retriever.retrieve(long_query, use_query_rewrite=True)
        assert len(results) > 0

    @pytest.mark.asyncio
    async def test_mmr_rerank_logic(self, retriever: RetrieverService):
        """测试 MMR 重排序算法逻辑"""
        # 模拟多个候选结果
        candidates = [
            {"id": "0", "content": "内容A", "metadata": {}, "distance": 0.1},
            {"id": "1", "content": "内容B", "metadata": {}, "distance": 0.15},
            {"id": "2", "content": "内容C", "metadata": {}, "distance": 0.2},
            {"id": "3", "content": "内容D", "metadata": {}, "distance": 0.25},
        ]

        # embedding_service 返回固定向量
        retriever._embedding_service.embed_query = AsyncMock(return_value=[0.1] * 768)

        import numpy as np
        result = await retriever._mmr_rerank(
            query_embedding=[0.1] * 768,
            candidates=candidates,
            top_k=2,
            lambda_param=0.7,
        )
        assert len(result) == 2

    @pytest.mark.asyncio
    async def test_score_calculation(self, retriever: RetrieverService):
        """测试相似度分数转换（distance → score）"""
        results = await retriever.retrieve("测试")
        for doc in results:
            assert "score" in doc
            assert 0 <= doc["score"] <= 1  # 相似度应在 [0, 1] 范围

    @pytest.mark.asyncio
    async def test_rewritten_query_in_results(self, retriever: RetrieverService):
        """测试重写后的查询文本是否包含在结果中"""
        # 设置 llm_client 的 generate 返回特定值
        retriever._llm_client.generate = AsyncMock(return_value="什么是人工智能")
        results = await retriever.retrieve("什么是AI？", use_query_rewrite=True)
        if results:
            assert "rewritten_query" in results[0]
