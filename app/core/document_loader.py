"""
文档加载器模块

支持多格式文档解析：PDF（pdfplumber）、Word（python-docx）、TXT、Markdown。
所有加载器统一返回 LangChain Document 对象，包含 page_content 和 metadata。
"""

import asyncio
import hashlib
import uuid
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from app.utils.logger import get_logger

logger = get_logger(__name__)

# 支持的文件扩展名
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


class DocumentLoader:
    """多格式文档加载器，根据文件扩展名分派到对应的解析器"""

    def __init__(self) -> None:
        self._document_id: str = ""

    @staticmethod
    def generate_document_id(filename: str) -> str:
        """基于文件名和时间戳生成唯一文档ID"""
        raw = f"{filename}_{uuid.uuid4().hex[:8]}"
        return hashlib.md5(raw.encode()).hexdigest()[:16]

    @staticmethod
    def get_file_extension(file_path: str) -> str:
        """获取文件扩展名（小写）"""
        return Path(file_path).suffix.lower()

    @classmethod
    def is_supported(cls, file_path: str) -> bool:
        """检查文件格式是否受支持"""
        return cls.get_file_extension(file_path) in SUPPORTED_EXTENSIONS

    async def load(self, file_path: str) -> list[Document]:
        """
        根据文件扩展名加载文档，返回统一的 Document 列表。

        Args:
            file_path: 文档文件路径

        Returns:
            LangChain Document 对象列表

        Raises:
            ValueError: 不支持的文件格式
            FileNotFoundError: 文件不存在
        """
        if not Path(file_path).exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        ext = self.get_file_extension(file_path)
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"不支持的文件格式: {ext}，仅支持 {', '.join(SUPPORTED_EXTENSIONS)}"
            )

        filename = Path(file_path).name
        self._document_id = self.generate_document_id(filename)
        logger.info(f"开始加载文档: {filename} (ID: {self._document_id})")

        # 根据扩展名分派加载器
        if ext == ".pdf":
            documents = await self._load_pdf(file_path)
        elif ext == ".docx":
            documents = await self._load_docx(file_path)
        elif ext == ".txt":
            documents = await self._load_txt(file_path)
        elif ext == ".md":
            documents = await self._load_md(file_path)
        else:
            documents = []

        # 注入统一的元数据
        for doc in documents:
            doc.metadata.update({
                "document_id": self._document_id,
                "filename": filename,
                "file_type": ext,
                "file_path": file_path,
            })

        logger.info(f"文档加载完成: {filename}，共 {len(documents)} 个段落")
        return documents

    async def _load_pdf(self, file_path: str) -> list[Document]:
        """
        使用 pdfplumber 加载 PDF 文档。
        pdfplumber 比 PyPDF2 对中文 PDF 的解析更准确，
        并能提取准确的页码和表格信息。
        """
        try:
            import pdfplumber
        except ImportError:
            raise ImportError("请安装 pdfplumber: pip install pdfplumber")

        documents: list[Document] = []

        def _parse() -> list[Document]:
            docs: list[Document] = []
            with pdfplumber.open(file_path) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    text = page.extract_text()
                    if text and text.strip():
                        docs.append(Document(
                            page_content=text.strip(),
                            metadata={
                                "page": page_num,
                                "total_pages": len(pdf.pages),
                                "source_type": "pdf",
                            },
                        ))
            return docs

        # pdfplumber 是同步CPU密集型操作，放入线程池执行
        documents = await asyncio.to_thread(_parse)

        if not documents:
            logger.warning(f"PDF文件 {file_path} 未提取到文本内容，可能为扫描件")

        return documents

    async def _load_docx(self, file_path: str) -> list[Document]:
        """
        使用 python-docx 加载 Word 文档。
        按段落切分，保留段落样式信息。
        """
        try:
            import docx
        except ImportError:
            raise ImportError("请安装 python-docx: pip install python-docx")

        def _parse() -> list[Document]:
            docs: list[Document] = []
            doc = docx.Document(file_path)

            paragraphs: list[str] = []
            for para in doc.paragraphs:
                text = para.text.strip()
                if text:
                    paragraphs.append(text)

            # 将相邻段落合并为较大的文本块，避免过于碎片化
            merged: list[str] = []
            buffer = ""
            for p in paragraphs:
                if len(buffer) + len(p) < 1000:
                    buffer += p + "\n"
                else:
                    if buffer:
                        merged.append(buffer.strip())
                    buffer = p + "\n"
            if buffer:
                merged.append(buffer.strip())

            for i, text in enumerate(merged):
                docs.append(Document(
                    page_content=text,
                    metadata={
                        "section": i + 1,
                        "source_type": "docx",
                    },
                ))
            return docs

        documents = await asyncio.to_thread(_parse)

        if not documents:
            logger.warning(f"Word文件 {file_path} 未提取到文本内容")

        return documents

    async def _load_txt(self, file_path: str) -> list[Document]:
        """
        加载纯文本文件。
        自动检测编码，按空行分割段落。
        """
        def _parse() -> list[Document]:
            # 尝试多种编码读取文件
            text: str = ""
            for encoding in ["utf-8", "gbk", "gb2312", "latin-1"]:
                try:
                    with open(file_path, "r", encoding=encoding) as f:
                        text = f.read()
                    break
                except (UnicodeDecodeError, UnicodeError):
                    continue

            if not text:
                raise ValueError(f"无法解码文件 {file_path}，尝试的编码均失败")

            docs: list[Document] = []
            # 按双换行分割段落
            paragraphs = text.split("\n\n")
            for i, para in enumerate(paragraphs):
                para = para.strip()
                if para:
                    docs.append(Document(
                        page_content=para,
                        metadata={
                            "paragraph": i + 1,
                            "source_type": "txt",
                        },
                    ))
            return docs

        documents = await asyncio.to_thread(_parse)
        logger.info(f"TXT文件加载完成: {len(documents)} 个段落")
        return documents

    async def _load_md(self, file_path: str) -> list[Document]:
        """
        加载 Markdown 文件。
        先按标题层级分割，再按段落细分。
        """
        def _parse() -> list[Document]:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            docs: list[Document] = []
            lines = content.split("\n")
            current_section = ""
            current_heading = ""

            for line in lines:
                # 检测 Markdown 标题行
                if line.startswith("#"):
                    # 保存上一个 section
                    if current_section.strip():
                        docs.append(Document(
                            page_content=current_section.strip(),
                            metadata={
                                "heading": current_heading or "正文",
                                "source_type": "markdown",
                            },
                        ))
                    current_heading = line.lstrip("#").strip()
                    current_section = line + "\n"
                else:
                    current_section += line + "\n"

            # 保存最后一个 section
            if current_section.strip():
                docs.append(Document(
                    page_content=current_section.strip(),
                    metadata={
                        "heading": current_heading or "正文",
                        "source_type": "markdown",
                    },
                ))

            return docs

        documents = await asyncio.to_thread(_parse)
        logger.info(f"Markdown文件加载完成: {len(documents)} 个章节")
        return documents
