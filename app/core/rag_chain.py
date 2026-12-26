"""
RAG 核心链路编排模块

这是整个系统的核心模块，负责编排完整的 RAG 流程：
用户问题 → 对话历史处理 → Query 重写 → 语义检索 → 上下文组装 → LLM 生成 → 返回结果

支持同步生成和流式生成（SSE）两种模式。
"""

import json
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timedelta
from typing import Any, AsyncIterator

from langchain_core.messages import HumanMessage, SystemMessage

from app.config import settings
from app.core.embeddings import EmbeddingService
from app.core.llm_client import LLMClient
from app.core.prompt_templates import (
    SYSTEM_PROMPT,
    CONDENSE_PROMPT,
    format_context,
    format_sources,
)
from app.core.retriever import RetrieverService
from app.core.vector_store import VectorStoreService
from app.utils.logger import get_logger

logger = get_logger(__name__)


class ConversationStore:
    """
    内存对话历史存储。

    生产环境可替换为 Redis，当前实现基于 OrderedDict 的 LRU 淘汰策略。
    超过 max_size 时自动清理最早的非活跃对话。
    """

    def __init__(self, max_size: int = 1000, ttl_minutes: int = 60) -> None:
        self._store: OrderedDict[str, list[dict[str, str]]] = OrderedDict()
        self._last_access: dict[str, datetime] = {}
        self._max_size = max_size
        self._ttl = timedelta(minutes=ttl_minutes)

    def get(self, conversation_id: str) -> list[dict[str, str]]:
        """获取指定对话的历史记录，并更新访问时间"""
        self._touch(conversation_id)
        return self._store.get(conversation_id, [])

    def add(self, conversation_id: str, role: str, content: str) -> None:
        """向对话历史添加一条消息"""
        if conversation_id not in self._store:
            self._store[conversation_id] = []
            self._evict_if_needed()
        self._store[conversation_id].append({"role": role, "content": content})
        # 保留最近 N 轮对话（每轮 2 条消息）
        max_messages = settings.max_history * 2
        if len(self._store[conversation_id]) > max_messages:
            self._store[conversation_id] = self._store[conversation_id][-max_messages:]
        self._last_access[conversation_id] = datetime.now()

    def remove(self, conversation_id: str) -> None:
        """删除指定对话"""
        self._store.pop(conversation_id, None)
        self._last_access.pop(conversation_id, None)

    def _touch(self, conversation_id: str) -> None:
        """更新对话的最后访问时间"""
        if conversation_id in self._last_access:
            self._last_access[conversation_id] = datetime.now()

    def _evict_if_needed(self) -> None:
        """LRU 淘汰：超过最大容量时清理最久未访问的对话"""
        while len(self._store) > self._max_size:
            oldest_id = next(iter(self._store))
            self._store.pop(oldest_id)
            self._last_access.pop(oldest_id, None)
            logger.info(f"LRU 淘汰过期对话: {oldest_id}")

    def cleanup_expired(self) -> int:
        """清理超过 TTL 未访问的对话，返回清理数量"""
        now = datetime.now()
        expired = [
            cid for cid, last in self._last_access.items()
            if now - last > self._ttl
        ]
        for cid in expired:
            self._store.pop(cid, None)
            self._last_access.pop(cid, None)
        if expired:
            logger.info(f"清理 {len(expired)} 个过期会话")
        return len(expired)


class RAGChain:
    """
    RAG 核心链路编排器。

    依赖：
    - RetrieverService: 语义检索
    - LLMClient: 大模型调用
    - ConversationStore: 对话历史管理
    """

    def __init__(
        self,
        retriever: RetrieverService,
        llm_client: LLMClient,
    ) -> None:
        self._retriever = retriever
        self._llm = llm_client
        self._conversations = ConversationStore(
            max_size=1000,
            ttl_minutes=60,
        )

    def _new_conversation_id(self) -> str:
        """生成新的对话 ID"""
        return uuid.uuid4().hex[:16]

    async def query(
        self,
        question: str,
        conversation_id: str | None = None,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        """
        同步 RAG 问答流程。

        流程：
        1. 获取/创建对话历史
        2. 检索相关文档
        3. 构建上下文和 Prompt
        4. 调用 LLM 生成回答
        5. 更新对话历史
        6. 返回结果

        Args:
            question: 用户问题
            conversation_id: 对话ID，为空则新建
            top_k: 检索数量

        Returns:
            包含 answer, sources, conversation_id, rewritten_query 的字典
        """
        start_time = time.time()
        top_k = top_k or settings.top_k

        # 1. 管理对话 ID
        if not conversation_id:
            conversation_id = self._new_conversation_id()
        logger.info(f"RAG查询开始: conversation_id={conversation_id[:8]}..., question='{question[:50]}...'")

        # 2. 检索相关文档
        results = await self._retriever.retrieve(question, top_k=top_k)
        rewritten_query = results[0].get("rewritten_query") if results else None

        # 3. 构建上下文
        context = format_context(results) if results else "暂无相关参考内容。"
        sources = format_sources(results)

        # 4. 获取对话历史并压缩
        history = self._conversations.get(conversation_id)
        condensed_history = ""
        if history:
            condensed_history = await self._condense_history(history)

        # 5. 构建消息
        system_content = SYSTEM_PROMPT.format(context=context, question=question)
        if condensed_history:
            system_content = f"[对话上下文]\n{condensed_history}\n\n{system_content}"

        messages = [
            SystemMessage(content=system_content),
            HumanMessage(content=question),
        ]

        # 6. LLM 生成
        answer = await self._llm.generate(messages)

        # 7. 更新对话历史
        self._conversations.add(conversation_id, "user", question)
        self._conversations.add(conversation_id, "assistant", answer)

        elapsed = time.time() - start_time
        logger.info(f"RAG查询完成: 耗时{elapsed:.2f}s, sources={len(sources)}")

        return {
            "answer": answer,
            "sources": sources,
            "conversation_id": conversation_id,
            "rewritten_query": rewritten_query,
            "tokens_used": self._llm.total_tokens,
        }

    async def query_stream(
        self,
        question: str,
        conversation_id: str | None = None,
        top_k: int | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """
        流式 RAG 问答流程（SSE）。

        先执行检索并 yield 来源信息，再逐 token yield 生成的回答。
        每个 yield 的字典格式: {"type": "sources"|"token"|"done"|"error", "data": ...}

        Args:
            question: 用户问题
            conversation_id: 对话ID
            top_k: 检索数量

        Yields:
            SSE 事件字典
        """
        top_k = top_k or settings.top_k

        if not conversation_id:
            conversation_id = self._new_conversation_id()

        try:
            # 1. 检索
            results = await self._retriever.retrieve(question, top_k=top_k)
            sources = format_sources(results)
            rewritten_query = results[0].get("rewritten_query") if results else None
            context = format_context(results) if results else "暂无相关参考内容。"

            # 先发送来源信息
            yield {
                "type": "sources",
                "data": {
                    "sources": sources,
                    "rewritten_query": rewritten_query,
                },
            }

            # 2. 构建 Prompt
            history = self._conversations.get(conversation_id)
            condensed_history = ""
            if history:
                condensed_history = await self._condense_history(history)

            system_content = SYSTEM_PROMPT.format(context=context, question=question)
            if condensed_history:
                system_content = f"[对话上下文]\n{condensed_history}\n\n{system_content}"

            messages = [
                SystemMessage(content=system_content),
                HumanMessage(content=question),
            ]

            # 3. 流式生成
            full_answer = ""
            async for token in self._llm.generate_stream(messages):
                full_answer += token
                yield {"type": "token", "data": token}

            # 4. 更新对话历史
            self._conversations.add(conversation_id, "user", question)
            self._conversations.add(conversation_id, "assistant", full_answer)

            # 5. 发送完成信号
            yield {
                "type": "done",
                "data": {
                    "conversation_id": conversation_id,
                    "tokens_used": self._llm.total_tokens,
                },
            }

        except Exception as e:
            logger.error(f"RAG流式查询失败: {e}")
            yield {"type": "error", "data": str(e)}

    async def _condense_history(self, history: list[dict[str, str]]) -> str:
        """
        使用 LLM 将较长对话历史压缩为简短摘要。

        Args:
            history: 对话历史消息列表

        Returns:
            压缩后的摘要文本
        """
        if len(history) <= 4:  # 少于4条消息不压缩
            return ""

        # 格式化历史为文本
        history_text = ""
        for msg in history[-10:]:  # 最多取最近10条
            role = "用户" if msg["role"] == "user" else "助手"
            history_text += f"{role}: {msg['content']}\n"

        try:
            prompt = CONDENSE_PROMPT.format(history=history_text)
            summary = await self._llm.generate(
                messages=[HumanMessage(content=prompt)],
                temperature=0.1,
                max_tokens=200,
            )
            return summary.strip()
        except Exception as e:
            logger.warning(f"对话历史压缩失败: {e}")
            return ""

    def get_history(self, conversation_id: str) -> list[dict[str, str]]:
        """获取指定对话的历史记录"""
        return self._conversations.get(conversation_id)

    def clear_history(self, conversation_id: str) -> None:
        """清除指定对话的历史记录"""
        self._conversations.remove(conversation_id)
