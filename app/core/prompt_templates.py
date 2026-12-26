"""
Prompt 模板管理模块

集中管理所有 LLM Prompt 模板，便于统一维护和版本管理。
包含：系统 RAG 提示词、Query 重写提示词、对话压缩提示词。
"""

# ========== RAG 系统提示词模板 ==========
# 变量: {context} - 检索到的参考文档内容
#       {question} - 用户原始问题

SYSTEM_PROMPT = """你是一个专业的知识问答助手。请严格根据以下检索到的参考内容回答用户的问题。

## 规则
1. 只基于提供的"参考内容"回答，绝对不要使用外部知识或编造信息
2. 如果参考内容不足以回答该问题，请明确告知用户："根据已有文档，无法回答该问题"
3. 在回答中标注信息来源，格式为 [来源: 文件名 第X页]
4. 回答应结构化、条理清晰，使用列表或分段来组织内容
5. 使用与用户提问相同的语言回答
6. 回答要简洁准确，不要冗长重复

## 参考内容
{context}

## 用户问题
{question}

## 回答"""


# ========== Query 重写提示词 ==========
# 变量: {question} - 用户原始问题
# 用于：在检索前将用户的简短/口语化问题改写为更完整的检索查询

QUERY_REWRITE_PROMPT = """请将以下用户问题改写为一个更适合语义检索的查询语句。

要求：
- 保留原问题的核心意图
- 补充可能缺失的上下文关键词，使查询更加完整和明确
- 如果原问题已经足够清晰完整，直接返回原问题
- 只输出改写后的查询文本，不要加任何说明或标记

原始问题：{question}
改写查询："""


# ========== 对话压缩/摘要提示词 ==========
# 变量: {history} - 对话历史
# 用于：多轮对话场景中将长对话历史压缩为简洁摘要

CONDENSE_PROMPT = """请将以下对话历史总结为一段简洁的上下文摘要，保留关键信息和用户意图。

要求：
- 提取用户关注的核心主题和问题
- 保留重要的术语、名称、数据等关键信息
- 摘要长度控制在 200 字以内
- 只输出摘要文本，不要加任何前缀

对话历史：
{history}

摘要："""


# ========== 工具函数 ==========

def format_context(documents: list) -> str:
    """
    将检索到的文档列表格式化为 Prompt 中的上下文文本。

    Args:
        documents: 检索结果列表，每项需包含 content, metadata 字典

    Returns:
        格式化后的上下文字符串
    """
    parts: list[str] = []
    for i, doc in enumerate(documents, start=1):
        metadata = doc.get("metadata", {}) if isinstance(doc, dict) else getattr(doc, "metadata", {})
        content = doc.get("content", "") if isinstance(doc, dict) else getattr(doc, "page_content", "")

        filename = metadata.get("filename", "未知文件")
        page = metadata.get("page", "")
        page_str = f" 第{page}页" if page else ""

        parts.append(
            f"[文档{i}] 来源: {filename}{page_str}\n{content}"
        )

    return "\n\n---\n\n".join(parts)


def format_sources(documents: list) -> list[dict]:
    """
    将检索结果格式化为 API 返回的引用来源列表。

    Args:
        documents: 检索结果列表

    Returns:
        标准化的来源列表
    """
    sources: list[dict] = []
    for doc in documents:
        metadata = doc.get("metadata", {}) if isinstance(doc, dict) else getattr(doc, "metadata", {})
        content = doc.get("content", "") if isinstance(doc, dict) else getattr(doc, "page_content", "")

        sources.append({
            "filename": metadata.get("filename", "未知文件"),
            "page": metadata.get("page"),
            "content": content[:300],  # 截断显示
            "score": doc.get("score", 0.0) if isinstance(doc, dict) else getattr(doc, "score", 0.0),
        })
    return sources
