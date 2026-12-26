"""
RAG 核心链路集成测试

端到端验证 RAG 流程：
1. 同步问答（检索→组装→生成）
2. 流式问答（SSE 事件流）
3. 对话历史管理
4. 错误处理
"""

from unittest.mock import AsyncMock

import pytest
from app.core.rag_chain import RAGChain, ConversationStore


class TestConversationStore:
    """对话历史存储测试"""

    @pytest.fixture
    def store(self) -> ConversationStore:
        return ConversationStore(max_size=10, ttl_minutes=60)

    def test_add_and_get(self, store: ConversationStore):
        """测试添加和获取对话历史"""
        store.add("conv1", "user", "你好")
        store.add("conv1", "assistant", "你好！有什么可以帮助你的？")

        history = store.get("conv1")
        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[0]["content"] == "你好"
        assert history[1]["role"] == "assistant"

    def test_new_conversation(self, store: ConversationStore):
        """新对话应返回空历史"""
        history = store.get("不存在的对话")
        assert history == []

    def test_history_trimming(self, store: ConversationStore):
        """测试对话历史长度限制"""
        max_messages = 20  # max_history=10 * 2
        for i in range(30):  # 添加 30 条消息（15 轮）
            store.add("conv1", "user", f"问题{i}")
            store.add("conv1", "assistant", f"回答{i}")

        history = store.get("conv1")
        assert len(history) <= max_messages

    def test_remove_conversation(self, store: ConversationStore):
        """测试删除对话"""
        store.add("conv1", "user", "测试")
        store.remove("conv1")
        assert store.get("conv1") == []

    def test_lru_eviction(self):
        """测试 LRU 淘汰机制"""
        store = ConversationStore(max_size=3, ttl_minutes=60)
        for i in range(5):
            cid = f"conv{i}"
            store.add(cid, "user", f"消息{i}")

        # 最早的两个对话应该已被淘汰
        assert store.get("conv0") == []
        assert store.get("conv1") == []


class TestRAGChain:
    """RAG 链路测试"""

    @pytest.fixture
    def rag_chain(self, mock_llm_client):
        """创建带有 mock 依赖的 RAG 链"""
        from app.core.retriever import RetrieverService

        # 创建 mock 检索器
        mock_vector_store = AsyncMock()
        mock_vector_store.search = AsyncMock(return_value=[
            {
                "id": "test_0",
                "content": "人工智能（AI）是计算机科学的一个分支。",
                "metadata": {"filename": "ai_intro.pdf", "page": 1, "document_id": "test123"},
                "distance": 0.05,
            },
        ])

        mock_embedding = AsyncMock()
        mock_embedding.embed_query = AsyncMock(return_value=[0.1] * 768)
        mock_embedding.embed_documents = AsyncMock(return_value=[[0.1] * 768])

        retriever = RetrieverService(
            vector_store=mock_vector_store,
            embedding_service=mock_embedding,
            llm_client=mock_llm_client,
        )

        return RAGChain(retriever=retriever, llm_client=mock_llm_client)

    @pytest.mark.asyncio
    async def test_sync_query(self, rag_chain: RAGChain):
        """测试同步问答"""
        result = await rag_chain.query("什么是人工智能？")
        assert "answer" in result
        assert "sources" in result
        assert "conversation_id" in result
        assert len(result["answer"]) > 0

    @pytest.mark.asyncio
    async def test_query_with_sources(self, rag_chain: RAGChain):
        """测试问答结果包含引用来源"""
        result = await rag_chain.query("什么是人工智能？")
        assert len(result["sources"]) > 0
        assert "filename" in result["sources"][0]
        assert "score" in result["sources"][0]

    @pytest.mark.asyncio
    async def test_stream_query(self, rag_chain: RAGChain):
        """测试流式问答"""
        events = []
        async for event in rag_chain.query_stream("什么是人工智能？"):
            events.append(event)

        assert len(events) > 0
        event_types = [e["type"] for e in events]
        assert "sources" in event_types
        assert "token" in event_types
        assert "done" in event_types

    @pytest.mark.asyncio
    async def test_conversation_persistence(self, rag_chain: RAGChain):
        """测试对话历史在多次请求间保持"""
        # 第一次请求
        result1 = await rag_chain.query("第一个问题", conversation_id="test_conv")
        conv_id = result1["conversation_id"]

        # 第二次请求，使用相同 conversation_id
        result2 = await rag_chain.query("第二个问题", conversation_id=conv_id)

        assert result2["conversation_id"] == conv_id
        history = rag_chain.get_history(conv_id)
        assert len(history) >= 2  # 至少有两轮对话

    @pytest.mark.asyncio
    async def test_new_conversation_id(self, rag_chain: RAGChain):
        """不提供 conversation_id 时应自动生成"""
        result1 = await rag_chain.query("问题1")
        result2 = await rag_chain.query("问题2")
        # 两次没有传 conversation_id，应该生成不同的ID
        assert result1["conversation_id"] != result2["conversation_id"]

    @pytest.mark.asyncio
    async def test_clear_history(self, rag_chain: RAGChain):
        """测试清除对话历史"""
        result = await rag_chain.query("测试问题", conversation_id="to_clear")
        rag_chain.clear_history("to_clear")
        history = rag_chain.get_history("to_clear")
        assert history == []

    @pytest.mark.asyncio
    async def test_rag_no_documents(self):
        """测试没有检索到文档时的行为"""
        mock_llm = AsyncMock()
        mock_llm.generate = AsyncMock(return_value="根据已有文档，无法回答该问题。")

        from app.core.retriever import RetrieverService

        mock_vs = AsyncMock()
        mock_vs.search = AsyncMock(return_value=[])

        mock_emb = AsyncMock()
        mock_emb.embed_query = AsyncMock(return_value=[0.1] * 768)

        retriever = RetrieverService(
            vector_store=mock_vs,
            embedding_service=mock_emb,
            llm_client=mock_llm,
        )

        chain = RAGChain(retriever=retriever, llm_client=mock_llm)
        result = await chain.query("不相关的问题")

        assert "answer" in result
        assert result["sources"] == []
