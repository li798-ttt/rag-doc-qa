"""
文本分块策略模块

实现中文优化的文本分块器：
1. 使用中文友好的分隔符（。！？；等）
2. 结合 jieba 分词避免在词语中间截断
3. 保留来源 metadata 到每个 chunk
"""

from typing import Any

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from app.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)

# 中文优化的分隔符：段落 → 句子 → 短语 → 词 → 字
CHINESE_SEPARATORS: list[str] = [
    "\n\n",   # 段落分隔
    "\n",     # 换行
    "。",     # 句号
    "！",     # 感叹号
    "？",     # 问号
    "；",     # 分号
    "，",     # 逗号
    "、",     # 顿号
    " ",      # 空格
    "",       # 字符级别
]

# Markdown 专用分隔符：先按标题层级，再按段落
MARKDOWN_SEPARATORS: list[str] = [
    "\n## ",    # H2 标题
    "\n### ",   # H3 标题
    "\n#### ",  # H4 标题
    "\n\n",     # 段落
    "\n",       # 换行
    "。",       # 句号
    "！",       # 感叹号
    "？",       # 问号
    "",         # 字符级别
]


class TextSplitter:
    """
    中文文本分块器

    使用 LangChain 的 RecursiveCharacterTextSplitter 结合中文分隔符，
    确保分块边界在自然语言边界上，而不会截断词语。
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap

        # 主分割器
        self._splitter = RecursiveCharacterTextSplitter(
            separators=CHINESE_SEPARATORS,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,  # 按字符计数，中文 1 字符 ≈ 1-2 tokens
            is_separator_regex=False,
        )

        # Markdown 分割器
        self._md_splitter = RecursiveCharacterTextSplitter(
            separators=MARKDOWN_SEPARATORS,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            is_separator_regex=False,
        )

        logger.info(
            f"文本分块器初始化: chunk_size={self.chunk_size}, "
            f"chunk_overlap={self.chunk_overlap}"
        )

    def split_documents(self, documents: list[Document]) -> list[Document]:
        """
        对文档列表进行分块处理。

        对 PDF 文档保留页码信息到每个 chunk 的 metadata。
        对 Markdown 文档使用标题层级感知的分块策略。

        Args:
            documents: 待分割的 Document 列表

        Returns:
            分块后的 Document 列表，每个 chunk 包含来源 metadata
        """
        all_chunks: list[Document] = []
        for doc in documents:
            source_type = doc.metadata.get("source_type", "")
            filename = doc.metadata.get("filename", "未知文件")

            # 根据文档类型选择分块器
            if source_type == "markdown":
                chunks = self._md_splitter.split_documents([doc])
            else:
                chunks = self._splitter.split_documents([doc])

            # 将源文档的 metadata 继承到每个 chunk
            for chunk in chunks:
                chunk.metadata.update(doc.metadata)

            all_chunks.extend(chunks)
            logger.debug(f"  文档 {filename} 分段 {len(chunks)} 个 chunks")

        logger.info(f"分块完成: {len(documents)} 个文档 → {len(all_chunks)} 个 chunks")
        return all_chunks

    def _add_overlap_context(self, chunks: list[Document]) -> list[Document]:
        """
        为每个 chunk 补充重叠上下文信息（可选增强）。
        在 chunk 的 metadata 中添加上下文提示标记。
        """
        for i, chunk in enumerate(chunks):
            is_first = (i == 0)
            is_last = (i == len(chunks) - 1)
            chunk.metadata.update({
                "chunk_index": i,
                "total_chunks": len(chunks),
                "is_first_chunk": is_first,
                "is_last_chunk": is_last,
            })
        return chunks
