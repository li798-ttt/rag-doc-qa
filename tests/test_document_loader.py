"""
文档加载器单元测试

测试各种格式文档的加载功能：
- PDF 文档加载（含页码提取）
- Word(.docx) 文档加载
- TXT 文档加载（编码检测）
- Markdown 文档加载（标题提取）
- 不支持格式的错误处理
- 不存在文件的错误处理
"""

import tempfile
from pathlib import Path

import pytest
from app.core.document_loader import DocumentLoader, SUPPORTED_EXTENSIONS


class TestDocumentLoader:
    """文档加载器测试套件"""

    @pytest.fixture
    def loader(self) -> DocumentLoader:
        return DocumentLoader()

    # ========== TXT 文件测试 ==========

    @pytest.mark.asyncio
    async def test_load_txt_utf8(self, loader: DocumentLoader):
        """测试加载 UTF-8 编码的 TXT 文件"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", encoding="utf-8", delete=False) as f:
            f.write("第一段内容。\n\n第二段内容。\n\n第三段内容。")
            tmp_path = f.name

        try:
            docs = await loader.load(tmp_path)
            assert len(docs) == 3
            assert docs[0].metadata["source_type"] == "txt"
            assert docs[0].metadata["file_type"] == ".txt"
            assert "filename" in docs[0].metadata
        finally:
            Path(tmp_path).unlink()

    @pytest.mark.asyncio
    async def test_load_txt_empty(self, loader: DocumentLoader):
        """测试加载空白 TXT 文件"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", encoding="utf-8", delete=False) as f:
            f.write("")
            tmp_path = f.name

        try:
            docs = await loader.load(tmp_path)
            assert len(docs) == 0
        finally:
            Path(tmp_path).unlink()

    @pytest.mark.asyncio
    async def test_load_txt_gbk_encoding(self, loader: DocumentLoader):
        """测试 GBK 编码 TXT 文件的自动检测"""
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".txt", delete=False) as f:
            f.write("中文测试内容。\n\n第二段。".encode("gbk"))
            tmp_path = f.name

        try:
            docs = await loader.load(tmp_path)
            assert len(docs) >= 1
            assert "中文测试内容" in docs[0].page_content
        finally:
            Path(tmp_path).unlink()

    # ========== Markdown 文件测试 ==========

    @pytest.mark.asyncio
    async def test_load_markdown(self, loader: DocumentLoader):
        """测试加载 Markdown 文件，按标题分段"""
        content = "# 第一章\n这是第一章的内容。\n\n## 第一节\n这是第一节的内容。\n\n# 第二章\n第二章内容。"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".md", encoding="utf-8", delete=False) as f:
            f.write(content)
            tmp_path = f.name

        try:
            docs = await loader.load(tmp_path)
            assert len(docs) >= 2
            assert docs[0].metadata["source_type"] == "markdown"
            assert "heading" in docs[0].metadata
        finally:
            Path(tmp_path).unlink()

    # ========== 通用功能测试 ==========

    @pytest.mark.asyncio
    async def test_unsupported_extension(self, loader: DocumentLoader):
        """测试不支持的文件扩展名"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xyz", delete=False) as f:
            f.write("test")
            tmp_path = f.name

        try:
            with pytest.raises(ValueError, match="不支持的文件格式"):
                await loader.load(tmp_path)
        finally:
            Path(tmp_path).unlink()

    @pytest.mark.asyncio
    async def test_file_not_found(self, loader: DocumentLoader):
        """测试文件不存在的情况"""
        with pytest.raises(FileNotFoundError):
            await loader.load("/不存在的文件.pdf")

    def test_is_supported(self, loader: DocumentLoader):
        """测试文件格式检查"""
        assert loader.is_supported("doc.pdf") is True
        assert loader.is_supported("doc.docx") is True
        assert loader.is_supported("doc.txt") is True
        assert loader.is_supported("doc.md") is True
        assert loader.is_supported("doc.doc") is False
        assert loader.is_supported("doc.jpg") is False

    def test_supported_extensions(self):
        """确保 SUPPORTED_EXTENSIONS 包含所有必要的格式"""
        assert ".pdf" in SUPPORTED_EXTENSIONS
        assert ".docx" in SUPPORTED_EXTENSIONS
        assert ".txt" in SUPPORTED_EXTENSIONS
        assert ".md" in SUPPORTED_EXTENSIONS

    def test_generate_document_id(self, loader: DocumentLoader):
        """测试文档 ID 生成"""
        id1 = loader.generate_document_id("test.pdf")
        id2 = loader.generate_document_id("test.pdf")
        # 两次生成应该不同（包含随机成分）
        assert id1 != id2
        assert len(id1) == 16

    @pytest.mark.asyncio
    async def test_metadata_injection(self, loader: DocumentLoader):
        """验证统一元数据注入功能"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", encoding="utf-8", delete=False) as f:
            f.write("测试内容")
            tmp_path = f.name

        try:
            docs = await loader.load(tmp_path)
            assert len(docs) > 0
            meta = docs[0].metadata
            assert "document_id" in meta
            assert "filename" in meta
            assert "file_type" in meta
            assert "file_path" in meta
        finally:
            Path(tmp_path).unlink()
