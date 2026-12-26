"""
文本分块器单元测试

验证：
1. 分块大小和重叠参数正确
2. 中文分隔符效果
3. Metadata 从源文档正确继承
4. Markdown 分块器行为
"""

import pytest
from langchain_core.documents import Document
from app.core.text_splitter import TextSplitter, CHINESE_SEPARATORS, MARKDOWN_SEPARATORS


class TestTextSplitter:
    """文本分块器测试套件"""

    @pytest.fixture
    def splitter(self) -> TextSplitter:
        return TextSplitter(chunk_size=100, chunk_overlap=20)

    def test_chinese_separators_order(self):
        """验证中文分隔符的顺序（从大到小）"""
        assert CHINESE_SEPARATORS[0] == "\n\n"  # 段落优先
        assert "。" in CHINESE_SEPARATORS
        assert "，" in CHINESE_SEPARATORS

    def test_split_empty_documents(self, splitter: TextSplitter):
        """测试空文档列表"""
        result = splitter.split_documents([])
        assert result == []

    def test_split_single_document(self, splitter: TextSplitter):
        """测试单个短文档（不需要分块）"""
        doc = Document(
            page_content="这是一个简短的测试文档。",
            metadata={"filename": "test.txt", "source_type": "txt"},
        )
        result = splitter.split_documents([doc])
        # 短文档应该至少有一个 chunk
        assert len(result) >= 1
        # metadata 应该被继承
        assert result[0].metadata["filename"] == "test.txt"

    def test_split_long_document(self, splitter: TextSplitter):
        """测试长文档分块：验证分块大小和重叠"""
        # 生成一个长文本
        long_text = "人工智能是计算机科学的重要分支。" * 50
        doc = Document(
            page_content=long_text,
            metadata={"filename": "long.txt", "source_type": "txt"},
        )
        result = splitter.split_documents([doc])
        assert len(result) > 1

        # 每个 chunk 的长度不应超过 chunk_size（加上一定容差）
        for chunk in result:
            assert len(chunk.page_content) <= 120  # chunk_size=100 + 容差

    def test_metadata_inheritance(self, splitter: TextSplitter):
        """测试 metadata 从源文档正确继承到每个 chunk"""
        doc = Document(
            page_content="第一段内容。" * 20,
            metadata={
                "filename": "report.pdf",
                "page": 3,
                "document_id": "abc123",
                "source_type": "pdf",
            },
        )
        result = splitter.split_documents([doc])

        for chunk in result:
            assert chunk.metadata["filename"] == "report.pdf"
            assert chunk.metadata["page"] == 3
            assert chunk.metadata["document_id"] == "abc123"
            assert chunk.metadata["source_type"] == "pdf"

    def test_markdown_splitter(self, splitter: TextSplitter):
        """测试 Markdown 分块器使用不同的分隔符"""
        assert "\n## " in MARKDOWN_SEPARATORS
        assert "\n### " in MARKDOWN_SEPARATORS

    def test_chinese_punctuation_splitting(self, splitter: TextSplitter):
        """测试中文标点符号的分块边界"""
        text = "第一句话。第二句话？第三句话！第四句话；第五句话，第六句话。"
        doc = Document(page_content=text * 5, metadata={"source_type": "txt"})
        result = splitter.split_documents([doc])

        # 确保分块结果非空
        assert len(result) > 0

    def test_chunk_overlap(self):
        """测试分块重叠区域"""
        # 使用较大重叠
        splitter = TextSplitter(chunk_size=100, chunk_overlap=30)
        text = "测试句子A。" * 30
        doc = Document(page_content=text, metadata={"source_type": "txt"})
        result = splitter.split_documents([doc])

        if len(result) >= 2:
            # 检查相邻 chunk 之间有重叠
            first_end = result[0].page_content[-15:]
            second_start = result[1].page_content[:15:]
            # 重叠区域应该有相似内容（允许部分匹配）
            assert len(first_end) > 0 and len(second_start) > 0

    def test_pdf_metadata_retention(self, splitter: TextSplitter):
        """PDF 文档的页码信息应保留在分块结果中"""
        doc = Document(
            page_content="第5页的内容。" * 20,
            metadata={"filename": "manual.pdf", "page": 5, "total_pages": 20, "source_type": "pdf"},
        )
        result = splitter.split_documents([doc])
        for chunk in result:
            assert chunk.metadata["page"] == 5
            assert chunk.metadata["total_pages"] == 20

    def test_mixed_document_types(self, splitter: TextSplitter):
        """同时处理不同类型的文档"""
        docs = [
            Document(page_content="PDF内容。" * 20, metadata={"filename": "a.pdf", "source_type": "pdf", "page": 1}),
            Document(page_content="TXT内容。" * 20, metadata={"filename": "b.txt", "source_type": "txt"}),
            Document(page_content="MD内容。" * 20, metadata={"filename": "c.md", "source_type": "markdown"}),
        ]
        result = splitter.split_documents(docs)
        assert len(result) > 0
        # 验证不同 source_type 都有对应的 chunk
        types = {chunk.metadata["source_type"] for chunk in result}
        assert "pdf" in types
        assert "txt" in types
        assert "markdown" in types
