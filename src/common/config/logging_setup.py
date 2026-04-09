"""集中式日志配置 — 统一格式、文件输出、自动轮转。

支持通过环境变量控制:
  OPENCLAW_LOG_LEVEL:     全局日志级别 (DEBUG/INFO/WARNING/ERROR), 默认 INFO
  OPENCLAW_LLM_LOG_LEVEL: LLM 模块日志级别, 默认跟随全局
  OPENCLAW_LOG_DIR:       日志目录, 默认 <project_root>/logs
"""

from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

_initialized = False

LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"
LLM_LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s [%(funcName)s]: %(message)s"

# 日志文件默认 10 MB，保留 5 个备份
_MAX_BYTES = 10 * 1024 * 1024
_BACKUP_COUNT = 5

_LEVEL_MAP = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
}


def _resolve_log_dir(log_dir: str | Path | None) -> Path:
    """解析日志目录路径。"""
    if log_dir is not None:
        return Path(log_dir)
    env_dir = os.environ.get("OPENCLAW_LOG_DIR")
    if env_dir:
        return Path(env_dir)
    try:
        from src import get_project_root

        return get_project_root() / "logs"
    except Exception:
        return Path("logs")


def setup_logging(
    component: str = "openclaw",
    level: int = logging.INFO,
    log_dir: str | Path | None = None,
    console: bool = True,
) -> None:
    """配置根 logger: 控制台 + RotatingFileHandler + LLM 专用日志。

    Args:
        component: 日志文件前缀, 如 "openclaw" → logs/openclaw.log
        level: 日志级别 (可被 OPENCLAW_LOG_LEVEL 环境变量覆盖)
        log_dir: 日志目录, 默认 <project_root>/logs
        console: 是否同时输出到 stderr
    """
    global _initialized
    if _initialized:
        return
    _initialized = True

    # 环境变量覆盖日志级别
    env_level = os.environ.get("OPENCLAW_LOG_LEVEL", "").upper()
    if env_level in _LEVEL_MAP:
        level = _LEVEL_MAP[env_level]

    root = logging.getLogger()
    root.setLevel(min(level, logging.DEBUG))  # root 允许最低级别通过
    root.handlers.clear()

    formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATEFMT)

    # ── 控制台 ──
    if console:
        ch = logging.StreamHandler()
        ch.setLevel(level)
        ch.setFormatter(formatter)
        root.addHandler(ch)

    # ── 主日志文件 ──
    log_dir = _resolve_log_dir(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / f"{component}.log"
    fh = RotatingFileHandler(
        log_file,
        maxBytes=_MAX_BYTES,
        backupCount=_BACKUP_COUNT,
        encoding="utf-8",
    )
    fh.setLevel(level)
    fh.setFormatter(formatter)
    root.addHandler(fh)

    # ── LLM 专用日志文件 (始终记录 DEBUG 级别) ──
    llm_level_str = os.environ.get("OPENCLAW_LLM_LOG_LEVEL", "").upper()
    llm_level = _LEVEL_MAP.get(llm_level_str, logging.DEBUG)

    llm_formatter = logging.Formatter(LLM_LOG_FORMAT, datefmt=LOG_DATEFMT)
    llm_file = log_dir / "llm.log"
    llm_fh = RotatingFileHandler(
        llm_file,
        maxBytes=_MAX_BYTES,
        backupCount=_BACKUP_COUNT,
        encoding="utf-8",
    )
    llm_fh.setLevel(llm_level)
    llm_fh.setFormatter(llm_formatter)

    # 为所有 llm.* 子 logger 添加 handler
    llm_logger = logging.getLogger("llm")
    llm_logger.addHandler(llm_fh)
    llm_logger.setLevel(llm_level)


def reset() -> None:
    """仅供测试: 重置初始化标记以便重新配置。"""
    global _initialized
    _initialized = False
