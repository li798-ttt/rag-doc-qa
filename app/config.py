"""
应用配置管理模块

使用 pydantic-settings 从 .env 文件和环境变量中读取配置。
所有配置项都有合理默认值，仅 DEEPSEEK_API_KEY 为必填项。
"""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """全局应用配置，自动从 .env 文件加载"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ========== DeepSeek API 配置 ==========
    deepseek_api_key: str
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    deepseek_model: str = "deepseek-chat"

    # ========== 嵌入模型配置 ==========
    embedding_model_name: str = "BAAI/bge-small-zh-v1.5"
    embedding_cache_dir: str = "./data/models"
    embedding_device: str = "cpu"

    # ========== ChromaDB 配置 ==========
    chroma_persist_dir: str = "./data/chroma"
    chroma_collection_name: str = "rag_documents"

    # ========== 文本分块配置 ==========
    chunk_size: int = 500
    chunk_overlap: int = 50

    # ========== 检索配置 ==========
    top_k: int = 5
    mmr_lambda: float = 0.7

    # ========== 对话配置 ==========
    max_history: int = 10
    conversation_max_tokens: int = 4000

    # ========== 服务配置 ==========
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"


# 全局单例配置
settings = Settings()
