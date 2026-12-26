"""
对话接口

提供 RAG 问答功能，支持同步和流式（SSE）两种模式。
POST /api/chat        - 同步问答
POST /api/chat/stream - 流式问答 (Server-Sent Events)
"""

import json
from typing import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.api.schemas import ChatRequest, ChatResponse, SourceChunk
from app.core.rag_chain import RAGChain
from app.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/chat", tags=["对话问答"])


async def get_rag_chain(request: Request) -> RAGChain:
    """依赖注入：从 app.state 获取 RAGChain 实例"""
    return request.app.state.rag_chain


@router.post("", response_model=ChatResponse)
async def chat(
    req: ChatRequest,
    rag_chain: RAGChain = Depends(get_rag_chain),
) -> ChatResponse:
    """
    同步 RAG 问答接口。

    请求体：
    - question: 要提问的问题（必填）
    - conversation_id: 对话ID，不传则自动创建新对话
    - top_k: 检索文档块数量，默认5

    返回：
    - answer: 基于检索结果生成的回答
    - sources: 引用的文档来源列表（含文件名、页码、内容摘要）
    - conversation_id: 当前对话ID
    - tokens_used: 本次消耗的Token数量
    """
    try:
        result = await rag_chain.query(
            question=req.question,
            conversation_id=req.conversation_id,
            top_k=req.top_k,
        )

        sources = [
            SourceChunk(
                content=s["content"],
                filename=s["filename"],
                page=s.get("page"),
                score=s["score"],
            )
            for s in result["sources"]
        ]

        return ChatResponse(
            answer=result["answer"],
            sources=sources,
            conversation_id=result["conversation_id"],
            rewritten_query=result.get("rewritten_query"),
            tokens_used=result["tokens_used"],
        )
    except Exception as e:
        logger.error(f"同步问答失败: {e}")
        raise HTTPException(status_code=500, detail=f"问答处理失败: {e}")


@router.post("/stream")
async def chat_stream(
    req: ChatRequest,
    rag_chain: RAGChain = Depends(get_rag_chain),
) -> StreamingResponse:
    """
    流式 RAG 问答接口（SSE）。

    事件类型：
    - sources: 检索到的文档来源（在第一个 token 之前发送）
    - token: LLM 生成的文本 token
    - done: 生成完成，包含 conversation_id
    - error: 错误信息

    客户端示例：
    ```javascript
    const eventSource = new EventSource('/api/chat/stream');
    eventSource.onmessage = (event) => {
        const { type, data } = JSON.parse(event.data);
        if (type === 'token') console.log(data);
        else if (type === 'done') console.log('完成:', data);
    };
    ```
    """
    async def event_generator() -> AsyncIterator[str]:
        try:
            async for event in rag_chain.query_stream(
                question=req.question,
                conversation_id=req.conversation_id,
                top_k=req.top_k,
            ):
                event_type = event["type"]
                event_data = event["data"]

                if event_type == "sources":
                    # 格式化来源信息为 SourceChunk 列表
                    sources_data = event_data.get("sources", []) if isinstance(event_data, dict) else []
                    sources = [
                        {
                            "content": s["content"],
                            "filename": s["filename"],
                            "page": s.get("page"),
                            "score": s["score"],
                        }
                        for s in sources_data
                    ]
                    payload = {
                        "type": "sources",
                        "data": {
                            "sources": sources,
                            "rewritten_query": event_data.get("rewritten_query") if isinstance(event_data, dict) else None,
                        },
                    }
                elif event_type == "token":
                    payload = {"type": "token", "data": event_data}
                elif event_type == "done":
                    payload = {"type": "done", "data": event_data}
                elif event_type == "error":
                    payload = {"type": "error", "data": event_data}
                else:
                    continue

                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

        except Exception as e:
            logger.error(f"SSE 流生成失败: {e}")
            yield f"data: {json.dumps({'type': 'error', 'data': str(e)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # 禁用 Nginx 缓冲
        },
    )
