"""
日志工具模块

提供统一的结构化日志记录器，支持控制台输出和文件持久化。
"""

import logging
import sys
from pathlib import Path
from datetime import datetime


def setup_logger(
    name: str = "rag-qa",
    level: str = "INFO",
    log_dir: str = "./logs",
) -> logging.Logger:
    """
    创建并配置一个结构化日志记录器。

    Args:
        name: 日志记录器名称
        level: 日志级别 (DEBUG/INFO/WARNING/ERROR)
        log_dir: 日志文件存储目录

    Returns:
        配置完成的 Logger 实例
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # 避免重复添加 handler
    if logger.handlers:
        return logger

    # 日志格式：[时间] [级别] [模块] 消息内容
    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)-7s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 控制台 handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件 handler（按日期命名）
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    file_handler = logging.FileHandler(
        filename=log_path / f"rag-qa-{today}.log",
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def get_logger(name: str = "rag-qa", level: str = "INFO") -> logging.Logger:
    """
    获取已配置的日志记录器（便捷函数）。
    如果 logger 不存在则创建一个新的。

    Args:
        name: 日志记录器名称
        level: 日志级别

    Returns:
        Logger 实例
    """
    existing = logging.getLogger(name)
    if existing.handlers:
        return existing
    return setup_logger(name, level)
