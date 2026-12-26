"""
pytest 共享配置和 fixtures

提供测试所需的 mock 对象和辅助函数，
避免在单元测试中依赖真实的外部服务。
"""

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

# 确保项目根目录在 sys.path 中
sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture
def sample_pdf_path() -> str:
    """返回测试用 PDF 文件路径（需手动放置测试文件）"""
    return str(Path(__file__).parent / "fixtures" / "sample.pdf")


@pytest.fixture
def sample_docx_path() -> str:
    """返回测试用 Word 文件路径"""
    return str(Path(__file__).parent / "fixtures" / "sample.docx")


@pytest.fixture
def sample_txt_path() -> str:
    """返回测试用 TXT 文件路径"""
    return str(Path(__file__).parent / "fixtures" / "sample.txt")


@pytest.fixture
def sample_md_path() -> str:
    """返回测试用 Markdown 文件路径"""
    return str(Path(__file__).parent / "fixtures" / "sample.md")


@pytest.fixture
def mock_embedding_service() -> AsyncMock:
    """模拟嵌入服务，返回固定维度向量"""
    svc = AsyncMock()
    svc.dimension = 768
    svc.embed_query = AsyncMock(return_value=[0.1] * 768)
    svc.embed_documents = AsyncMock(return_value=[[0.1] * 768])
    svc.initialize = AsyncMock()
    svc.health_check = AsyncMock(return_value=True)
    return svc


@pytest.fixture
def mock_vector_store() -> AsyncMock:
    """模拟向量存储"""
    store = AsyncMock()
    store.initialize = AsyncMock()
    store.add_documents = AsyncMock(return_value=5)
    store.search = AsyncMock(return_value=[
        {
            "id": "test_0",
            "content": "测试内容片段1",
            "metadata": {"filename": "test.pdf", "page": 1, "document_id": "abc123"},
            "distance": 0.1,
        },
        {
            "id": "test_1",
            "content": "测试内容片段2",
            "metadata": {"filename": "test.pdf", "page": 2, "document_id": "abc123"},
            "distance": 0.2,
        },
    ])
    store.list_documents = AsyncMock(return_value=[
        {"document_id": "abc123", "filename": "test.pdf", "chunk_count": 5, "created_at": "2024-01-01"}
    ])
    store.delete_document = AsyncMock(return_value=5)
    store.document_count = AsyncMock(return_value=1)
    store.total_chunk_count = AsyncMock(return_value=5)
    return store


@pytest.fixture
def mock_llm_client() -> AsyncMock:
    """模拟 LLM 客户端"""
    client = AsyncMock()
    client.initialize = AsyncMock()
    client.generate = AsyncMock(return_value="这是一个测试回答。")
    client.total_tokens = 100

    async def mock_stream(*args, **kwargs):
        for token in ["这是", "一个", "测试", "回答"]:
            yield token

    client.generate_stream = mock_stream
    return client


@pytest.fixture
def sample_documents() -> list:
    """创建测试用的 LangChain Document 列表"""
    from langchain_core.documents import Document
    return [
        Document(
            page_content="人工智能是计算机科学的一个分支，致力于创建能够执行需要人类智能的任务的系统。",
            metadata={"filename": "ai_intro.pdf", "page": 1, "source_type": "pdf", "document_id": "test123"},
        ),
        Document(
            page_content="机器学习是人工智能的子领域，通过数据和算法使计算机能够学习和改进。",
            metadata={"filename": "ai_intro.pdf", "page": 2, "source_type": "pdf", "document_id": "test123"},
        ),
        Document(
            page_content="深度学习使用多层神经网络来处理复杂的模式识别任务。",
            metadata={"filename": "ai_intro.pdf", "page": 3, "source_type": "pdf", "document_id": "test123"},
        ),
    ]
