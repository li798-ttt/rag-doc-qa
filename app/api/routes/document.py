"""
文档管理接口

提供文档的上传、列表、删除功能。
POST /api/documents/upload  - 上传并索引文档
GET  /api/documents/        - 列出所有已索引文档
DELETE /api/documents/{id}  - 删除指定文档
"""

import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile

from app.api.schemas import (
    DocumentDeleteResponse,
    DocumentListItem,
    DocumentListResponse,
    DocumentUploadResponse,
)
from app.core.document_loader import DocumentLoader, SUPPORTED_EXTENSIONS
from app.core.embeddings import EmbeddingService
from app.core.text_splitter import TextSplitter
from app.core.vector_store import VectorStoreService
from app.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/documents", tags=["文档管理"])

# 上传文件保存目录
UPLOAD_DIR = Path("./data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


async def get_doc_loader() -> DocumentLoader:
    """依赖注入：文档加载器"""
    return DocumentLoader()


async def get_text_splitter() -> TextSplitter:
    """依赖注入：文本分块器"""
    return TextSplitter()


async def get_embedding_service(request: Request) -> EmbeddingService:
    """依赖注入：从 app.state 获取嵌入服务"""
    return request.app.state.embedding_service


async def get_vector_store(request: Request) -> VectorStoreService:
    """依赖注入：从 app.state 获取向量存储"""
    return request.app.state.vector_store


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(..., description="要上传的文档文件"),
    doc_loader: DocumentLoader = Depends(get_doc_loader),
    text_splitter: TextSplitter = Depends(get_text_splitter),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    vector_store: VectorStoreService = Depends(get_vector_store),
) -> DocumentUploadResponse:
    """
    上传文档文件并自动进行解析、分块、向量化、存储。

    支持格式：PDF、Word(.docx)、TXT、Markdown(.md)
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="未提供文件名")

    # 验证文件类型
    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件格式: {ext}，仅支持 {', '.join(SUPPORTED_EXTENSIONS)}",
        )

    # 保存上传文件
    safe_filename = f"{uuid.uuid4().hex}_{file.filename}"
    file_path = UPLOAD_DIR / safe_filename

    try:
        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)
        logger.info(f"文件已保存: {file_path}")
    except Exception as e:
        logger.error(f"文件保存失败: {e}")
        raise HTTPException(status_code=500, detail=f"文件保存失败: {e}")

    try:
        # 加载文档
        documents = await doc_loader.load(str(file_path))

        if not documents:
            raise HTTPException(status_code=400, detail="文档内容为空或无法解析")

        # 分块
        chunks = text_splitter.split_documents(documents)

        if not chunks:
            raise HTTPException(status_code=400, detail="文档分块结果为空")

        # 向量化 + 存储
        document_id = doc_loader._document_id
        chunk_count = await vector_store.add_documents(chunks, document_id)

        logger.info(f"文档处理成功: {file.filename} → {chunk_count} chunks")

        return DocumentUploadResponse(
            document_id=document_id,
            filename=file.filename,
            chunk_count=chunk_count,
            status="processed",
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"文档处理失败: {e}")
        raise HTTPException(status_code=500, detail=f"文档处理失败: {e}")


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    vector_store: VectorStoreService = Depends(get_vector_store),
) -> DocumentListResponse:
    """列出所有已上传并索引的文档"""
    try:
        docs = await vector_store.list_documents()
        items = [
            DocumentListItem(
                document_id=doc["document_id"],
                filename=doc["filename"],
                chunk_count=doc["chunk_count"],
                created_at=doc.get("created_at", ""),
            )
            for doc in docs
        ]
        return DocumentListResponse(documents=items, total=len(items))
    except Exception as e:
        logger.error(f"获取文档列表失败: {e}")
        raise HTTPException(status_code=500, detail=f"获取文档列表失败: {e}")


@router.delete("/{document_id}", response_model=DocumentDeleteResponse)
async def delete_document(
    document_id: str,
    vector_store: VectorStoreService = Depends(get_vector_store),
) -> DocumentDeleteResponse:
    """删除指定文档及其所有向量数据"""
    try:
        deleted_count = await vector_store.delete_document(document_id)
        if deleted_count == 0:
            raise HTTPException(status_code=404, detail=f"未找到文档: {document_id}")
        return DocumentDeleteResponse(
            document_id=document_id,
            deleted_chunks=deleted_count,
            status="deleted",
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"删除文档失败: {e}")
        raise HTTPException(status_code=500, detail=f"删除文档失败: {e}")
