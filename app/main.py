"""
FastAPI 应用入口

负责：
1. 应用生命周期管理（启动时初始化所有服务，关闭时清理资源）
2. 注册路由和中间件
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import chat, document
from app.config import settings
from app.core.embeddings import EmbeddingService
from app.core.llm_client import LLMClient
from app.core.rag_chain import RAGChain
from app.core.retriever import RetrieverService
from app.core.vector_store import VectorStoreService
from app.utils.logger import setup_logger

# 初始化全局日志
logger = setup_logger("rag-qa", settings.log_level)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    应用生命周期管理。

    启动时：初始化嵌入模型 → ChromaDB → LLM客户端 → RAG链路
    关闭时：ChromaDB 自动持久化到磁盘
    """
    logger.info("=" * 50)
    logger.info("正在启动 RAG 智能问答系统...")
    logger.info(f"嵌入模型: {settings.embedding_model_name}")
    logger.info(f"LLM 模型: {settings.deepseek_model}")
    logger.info(f"ChromaDB: {settings.chroma_persist_dir}")
    logger.info("=" * 50)

    # 确保目录存在
    Path(settings.chroma_persist_dir).mkdir(parents=True, exist_ok=True)
    Path("./data/uploads").mkdir(parents=True, exist_ok=True)

    # 初始化嵌入服务
    embedding_service = EmbeddingService()
    try:
        await embedding_service.initialize()
    except Exception as e:
        logger.error(f"嵌入服务初始化失败: {e}")
        logger.error("请检查网络连接或设置 HF_ENDPOINT=https://hf-mirror.com")
        raise

    # 初始化向量存储
    vector_store = VectorStoreService(embedding_service=embedding_service)
    try:
        await vector_store.initialize()
    except Exception as e:
        logger.error(f"向量存储初始化失败: {e}")
        raise

    # 初始化 LLM 客户端
    llm_client = LLMClient()
    try:
        await llm_client.initialize()
    except Exception as e:
        logger.error(f"LLM 客户端初始化失败: {e}")
        logger.error("请检查 .env 中 DEEPSEEK_API_KEY 是否正确配置")
        raise

    # 初始化检索器
    retriever = RetrieverService(
        vector_store=vector_store,
        embedding_service=embedding_service,
        llm_client=llm_client,
    )

    # 初始化 RAG 链路
    rag_chain = RAGChain(retriever=retriever, llm_client=llm_client)

    # 注入到 app.state 供路由使用
    app.state.embedding_service = embedding_service
    app.state.vector_store = vector_store
    app.state.llm_client = llm_client
    app.state.rag_chain = rag_chain

    logger.info("RAG 智能问答系统启动完成")
    yield
    logger.info("RAG 智能问答系统正在关闭...")


def create_app() -> FastAPI:
    """创建并配置 FastAPI 应用实例"""
    app = FastAPI(
        title="RAG Q&A Agent",
        description="基于 DeepSeek 的智能文档问答系统——支持 PDF/Word/TXT/Markdown 文档上传和语义检索问答",
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # CORS 中间件
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 注册路由
    app.include_router(document.router)
    app.include_router(chat.router)

    # 健康检查
    @app.get("/api/health", tags=["系统"])
    async def health_check(request: Request) -> dict:
        """系统健康检查，验证所有依赖服务状态"""
        try:
            vs = request.app.state.vector_store
            doc_count = await vs.document_count()
            embedding_ok = True
        except Exception:
            doc_count = 0
            embedding_ok = False

        return {
            "status": "healthy" if embedding_ok else "degraded",
            "embedding_model": settings.embedding_model_name,
            "embedding_loaded": embedding_ok,
            "chroma_collection": settings.chroma_collection_name,
            "document_count": doc_count,
        }

    # 全局异常处理
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error(f"未捕获异常: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "detail": f"服务器内部错误: {str(exc)}",
                "error_code": "INTERNAL_ERROR",
            },
        )

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
        reload=True,
    )
