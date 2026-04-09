"""
运行时配置存储 — 持久化 LLM 和 Agent 配置到 JSON 文件。

前端可通过 REST API 读取/修改配置, 新的 WebSocket 会话会自动使用最新配置。
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# 默认配置文件路径
from src import get_project_root

_DEFAULT_CONFIG_PATH = get_project_root() / "configs" / "runtime_config.json"

# 支持的云端预置列表
SUPPORTED_PRESETS = ["openai", "dashscope", "anthropic", "modelscope"]

# 默认配置
DEFAULT_CONFIG: Dict[str, Any] = {
    "llm_strategy": "cloud_only",
    "cloud_preset": "modelscope",
    "cloud_api_key": "",
    "cloud_model": "",
    "cloud_base_url": "",
    "max_iterations": 50,
    "timeout": 120,
    "condenser_max_tokens": 4096,
    "condenser_keep_recent": 6,
}


class ConfigStore:
    """线程安全的运行时配置存储。

    优先级: 前端设置 > 环境变量 > 配置文件 > 默认值。
    """

    def __init__(self, config_path: Optional[Path] = None) -> None:
        self._path = config_path or _DEFAULT_CONFIG_PATH
        self._lock = threading.Lock()
        self._config: Dict[str, Any] = {}
        self._load()

    def _load(self) -> None:
        """从文件加载配置, 合并环境变量。"""
        config = dict(DEFAULT_CONFIG)

        # 从文件读取
        if self._path.exists():
            try:
                with open(self._path, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                config.update({k: v for k, v in saved.items() if k in DEFAULT_CONFIG})
                logger.info("已加载运行时配置: %s", self._path)
            except (json.JSONDecodeError, OSError) as e:
                logger.warning("配置文件读取失败: %s", e)

        # 环境变量覆盖 (仅当配置文件中没有有效值时)
        env_overrides = {
            "llm_strategy": os.environ.get("OPENCLAW_LLM_STRATEGY"),
            "cloud_preset": os.environ.get("OPENCLAW_CLOUD_PRESET"),
            "cloud_api_key": os.environ.get("MODELSCOPE_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("DASHSCOPE_API_KEY")
            or os.environ.get("LLM_CLOUD_API_KEY"),
            "cloud_model": os.environ.get("LLM_CLOUD_MODEL"),
            "cloud_base_url": os.environ.get("LLM_CLOUD_BASE_URL"),
            "max_iterations": os.environ.get("OPENCLAW_MAX_ITERATIONS"),
            "timeout": os.environ.get("OPENCLAW_TIMEOUT"),
        }
        for key, val in env_overrides.items():
            if val and not config.get(key):
                if key in (
                    "max_iterations",
                    "timeout",
                    "condenser_max_tokens",
                    "condenser_keep_recent",
                ):
                    try:
                        config[key] = int(val)
                    except ValueError:
                        pass
                else:
                    config[key] = val

        self._config = config

    def get_all(self) -> Dict[str, Any]:
        """返回所有配置 (不包含敏感信息的完整版)。"""
        with self._lock:
            result = dict(self._config)
            # API Key 脱敏
            if result.get("cloud_api_key"):
                key = result["cloud_api_key"]
                if len(key) > 8:
                    result["cloud_api_key_masked"] = key[:4] + "****" + key[-4:]
                else:
                    result["cloud_api_key_masked"] = "****"
                result["cloud_api_key_set"] = True
            else:
                result["cloud_api_key_masked"] = ""
                result["cloud_api_key_set"] = False
            # 不在 GET 中返回原始 key
            result.pop("cloud_api_key", None)
            return result

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._config.get(key, default)

    def update(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        """更新配置并持久化到文件。

        Returns:
            更新后的完整配置 (脱敏版)。
        """
        with self._lock:
            for key, val in updates.items():
                if key not in DEFAULT_CONFIG:
                    continue
                # 空字符串的 api_key 表示不修改
                if key == "cloud_api_key" and val == "":
                    continue
                if key in (
                    "max_iterations",
                    "timeout",
                    "condenser_max_tokens",
                    "condenser_keep_recent",
                ):
                    try:
                        self._config[key] = int(val)
                    except (ValueError, TypeError):
                        continue
                else:
                    self._config[key] = val

            self._save()

        # 同步到环境变量 (供 create_llm_router 使用)
        self._sync_to_env()

        return self.get_all()

    def get_raw(self, key: str, default: Any = None) -> Any:
        """获取原始值 (包含敏感信息)。"""
        with self._lock:
            return self._config.get(key, default)

    def _save(self) -> None:
        """持久化到 JSON 文件。"""
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._path, "w", encoding="utf-8") as f:
                json.dump(self._config, f, ensure_ascii=False, indent=2)
            logger.info("配置已保存: %s", self._path)
        except OSError as e:
            logger.error("配置保存失败: %s", e)

    def _sync_to_env(self) -> None:
        """将关键配置同步到环境变量, 使 create_llm_router 可用。"""
        mapping = {
            "llm_strategy": "OPENCLAW_LLM_STRATEGY",
            "cloud_preset": "OPENCLAW_CLOUD_PRESET",
            "cloud_model": "LLM_CLOUD_MODEL",
            "cloud_base_url": "LLM_CLOUD_BASE_URL",
            "max_iterations": "OPENCLAW_MAX_ITERATIONS",
        }
        for config_key, env_key in mapping.items():
            val = self._config.get(config_key)
            if val:
                os.environ[env_key] = str(val)

        # API Key 需要根据 preset 设置到正确的环境变量
        api_key = self._config.get("cloud_api_key", "")
        if api_key:
            preset = self._config.get("cloud_preset", "")
            preset_env_map = {
                "openai": "OPENAI_API_KEY",
                "dashscope": "DASHSCOPE_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY",
                "modelscope": "MODELSCOPE_API_KEY",
            }
            env_key = preset_env_map.get(preset, "LLM_CLOUD_API_KEY")
            os.environ[env_key] = api_key
            os.environ["LLM_CLOUD_API_KEY"] = api_key


# 全局单例
_global_config: Optional[ConfigStore] = None
_init_lock = threading.Lock()


def get_config_store() -> ConfigStore:
    """获取全局配置存储单例。

    注意: 推荐改用 config.unified.get_config() 获取 UnifiedConfig 实例,
    此函数保留向后兼容。
    """
    global _global_config
    if _global_config is None:
        with _init_lock:
            if _global_config is None:
                _global_config = ConfigStore()
                # 启动时同步到环境变量
                _global_config._sync_to_env()
    return _global_config
