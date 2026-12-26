"""
LLM 调用封装模块

封装 DeepSeek API 调用，通过 OpenAI 兼容接口访问。
功能：
1. 同步和流式两种生成模式
2. tenacity 指数退避重试（最多3次）
3. Token 用量统计
"""

import asyncio
from typing import Any, AsyncIterator

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, AIMessage
from openai import (
    APIError,
    APITimeoutError,
    RateLimitError,
)

from app.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)

# 可重试的错误类型
RETRYABLE_ERRORS = (RateLimitError, APITimeoutError, APIError)


class LLMClient:
    """DeepSeek LLM 客户端，支持重试和流式输出"""

    def __init__(self) -> None:
        self._client: Any = None
        self._total_tokens: int = 0
        self._prompt_tokens: int = 0
        self._completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    async def initialize(self) -> None:
        """初始化 LangChain ChatOpenAI 客户端，指向 DeepSeek API"""
        try:
            from langchain_openai import ChatOpenAI

            self._client = ChatOpenAI(
                model=settings.deepseek_model,
                openai_api_key=settings.deepseek_api_key,
                openai_api_base=settings.deepseek_base_url,
                temperature=0.3,
                max_tokens=2048,
                request_timeout=60,
                max_retries=1,  # 我们自己管理重试
            )
            logger.info(f"LLM 客户端初始化完成: model={settings.deepseek_model}")
        except Exception as e:
            logger.error(f"LLM 客户端初始化失败: {e}")
            raise

    async def generate(
        self,
        messages: list[BaseMessage],
        temperature: float = 0.3,
        max_tokens: int = 2048,
        max_retries: int = 3,
    ) -> str:
        """
        同步生成文本（非流式）。

        Args:
            messages: LangChain 消息列表
            temperature: 生成温度
            max_tokens: 最大生成 token 数
            max_retries: 最大重试次数

        Returns:
            生成的完整文本
        """
        if not self._client:
            await self.initialize()

        last_error: Exception | None = None
        for attempt in range(max_retries):
            try:
                response = await self._client.ainvoke(
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )

                content: str = response.content if hasattr(response, "content") else str(response)
                self._record_usage(response)
                return content.strip()

            except RETRYABLE_ERRORS as e:
                last_error = e
                wait_time = 2 ** attempt  # 1s, 2s, 4s
                logger.warning(
                    f"LLM 调用失败 (attempt {attempt + 1}/{max_retries}): {e}. "
                    f"等待 {wait_time}s 后重试..."
                )
                await asyncio.sleep(wait_time)

            except Exception as e:
                logger.error(f"LLM 调用不可重试错误: {e}")
                raise

        logger.error(f"LLM 调用最终失败，已重试 {max_retries} 次")
        raise last_error  # type: ignore[misc]

    async def generate_stream(
        self,
        messages: list[BaseMessage],
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> AsyncIterator[str]:
        """
        流式生成文本。

        Args:
            messages: LangChain 消息列表
            temperature: 生成温度
            max_tokens: 最大生成 token 数

        Yields:
            逐 token 的文本片段
        """
        if not self._client:
            await self.initialize()

        try:
            async for chunk in self._client.astream(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
            ):
                if hasattr(chunk, "content") and chunk.content:
                    yield chunk.content
        except RETRYABLE_ERRORS as e:
            logger.error(f"LLM 流式调用失败: {e}")
            yield f"\n[生成出错: {e}]"
        except Exception as e:
            logger.error(f"LLM 流式调用不可预知错误: {e}")
            yield f"\n[生成出错: {e}]"

    @staticmethod
    def build_messages(
        system_prompt: str,
        user_message: str,
        history: list[dict[str, str]] | None = None,
    ) -> list[BaseMessage]:
        """
        构建 LangChain 消息列表。

        Args:
            system_prompt: 系统提示词
            user_message: 用户当前消息
            history: 历史对话 [{"role": "user"/"assistant", "content": "..."}]

        Returns:
            构建好的消息列表
        """
        messages: list[BaseMessage] = [SystemMessage(content=system_prompt)]

        # 添加历史对话
        if history:
            for msg in history[-settings.max_history * 2:]:  # 每轮对话 = 2 条消息
                role = msg.get("role", "")
                content = msg.get("content", "")
                if role == "user":
                    messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    messages.append(AIMessage(content=content))

        # 添加当前问题
        messages.append(HumanMessage(content=user_message))
        return messages

    def _record_usage(self, response: Any) -> None:
        """记录 token 使用量（如果 API 返回了 usage 信息）"""
        try:
            if hasattr(response, "usage_metadata") and response.usage_metadata:
                usage = response.usage_metadata
                self._prompt_tokens += usage.get("input_tokens", 0)
                self._completion_tokens += usage.get("output_tokens", 0)
                self._total_tokens += usage.get("total_tokens", 0)
                logger.debug(
                    f"Token 用量: prompt={usage.get('input_tokens', 0)}, "
                    f"completion={usage.get('output_tokens', 0)}"
                )
        except Exception:
            pass  # 忽略 token 统计错误，不影响主流程
