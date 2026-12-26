"""
API 数据模型定义

包含所有请求/响应的 Pydantic 模型，用于 FastAPI 的数据验证和 API 文档生成。
"""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


# ========== 文档管理相关模型 ==========

class DocumentUploadResponse(BaseModel):
    """文档上传成功响应"""
    document_id: str = Field(..., description="文档唯一标识符 (UUID)")
    filename: str = Field(..., description="原始文件名")
    chunk_count: int = Field(..., description="文档被分割的块数量")
    status: str = Field(default="processed", description="处理状态")


class DocumentListItem(BaseModel):
    """文档列表项"""
    document_id: str = Field(..., description="文档唯一标识符")
    filename: str = Field(..., description="原始文件名")
    chunk_count: int = Field(..., description="分块数量")
    created_at: str = Field(..., description="上传时间")


class DocumentListResponse(BaseModel):
    """文档列表响应"""
    documents: list[DocumentListItem] = Field(default_factory=list, description="文档列表")
    total: int = Field(default=0, description="文档总数")


class DocumentDeleteResponse(BaseModel):
    """文档删除响应"""
    document_id: str = Field(..., description="被删除的文档ID")
    deleted_chunks: int = Field(..., description="删除的块数量")
    status: str = Field(default="deleted", description="操作状态")


# ========== 对话相关模型 ==========

class ChatRequest(BaseModel):
    """对话请求"""
    question: str = Field(..., min_length=1, max_length=5000, description="用户问题")
    conversation_id: str | None = Field(default=None, description="对话ID，为空则新建对话")
    top_k: int = Field(default=5, ge=1, le=20, description="检索返回的文档块数量")


class SourceChunk(BaseModel):
    """检索结果来源块"""
    content: str = Field(..., description="文档块内容")
    filename: str = Field(..., description="来源文件名")
    page: int | None = Field(default=None, description="来源页码")
    score: float = Field(..., description="相似度分数")


class ChatResponse(BaseModel):
    """对话响应"""
    answer: str = Field(..., description="LLM生成的回答")
    sources: list[SourceChunk] = Field(default_factory=list, description="引用来源列表")
    conversation_id: str = Field(..., description="对话ID")
    rewritten_query: str | None = Field(default=None, description="重写后的查询语句")
    tokens_used: int = Field(default=0, description="本次使用的Token数")


class StreamSourceEvent(BaseModel):
    """SSE流式—来源事件"""
    type: str = Field(default="sources")
    data: list[SourceChunk]


class StreamTokenEvent(BaseModel):
    """SSE流式—Token事件"""
    type: str = Field(default="token")
    data: str


class StreamDoneEvent(BaseModel):
    """SSE流式—完成事件"""
    type: str = Field(default="done")
    data: dict[str, Any] = Field(default_factory=dict)


# ========== 通用模型 ==========

class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str = Field(..., description="服务状态")
    embedding_model: str = Field(..., description="当前使用的嵌入模型")
    embedding_loaded: bool = Field(..., description="嵌入模型是否已加载")
    chroma_collection: str = Field(..., description="ChromaDB集合名称")
    document_count: int = Field(default=0, description="已索引文档数")


class ErrorResponse(BaseModel):
    """通用错误响应"""
    detail: str = Field(..., description="错误详情")
    error_code: str | None = Field(default=None, description="错误码")
