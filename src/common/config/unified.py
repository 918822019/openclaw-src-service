"""
统一配置系统 — 合并 YAML / JSON / 环境变量为单一配置源。

优先级 (高到低):
  1. 环境变量 (OPENCLAW_* / LLM_CLOUD_* / MODELSCOPE_API_KEY 等)
  2. 运行时 JSON (configs/runtime_config.json, 可通过 REST API 修改)
  3. YAML 声明 (configs/llm_config.yaml, 项目级默认值)
  4. 硬编码默认值

设计:
  - 所有组件通过 get_config() 获取同一个 UnifiedConfig 实例
  - 完全替代 ConfigStore, 兼容其 get/update/get_all/get_raw 接口
  - 支持 config.llm.strategy / config.agent.max_iterations 等嵌套访问
"""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

from src import get_project_root

_PROJECT_ROOT = get_project_root()
_YAML_PATH = _PROJECT_ROOT / "configs" / "llm_config.yaml"
_JSON_PATH = _PROJECT_ROOT / "configs" / "runtime_config.json"


# ─── 配置数据类 ─────────────────────────────────────────────────────


@dataclass
class LLMConfig:
    """LLM 相关配置。"""

    strategy: str = "cloud_only"
    # 本地
    local_model: str = "qwen3:0.6b"
    local_base_url: str = "http://localhost:11434"
    local_timeout: int = 120
    # 云端
    cloud_preset: str = "modelscope"
    cloud_api_key: str = ""
    cloud_model: str = ""
    cloud_base_url: str = ""
    cloud_timeout: int = 60
    # 路由
    auto_upgrade: bool = True
    auto_fallback: bool = True


@dataclass
class AgentConfig:
    """Agent 行为配置。"""

    max_iterations: int = 50
    timeout: int = 120
    condenser_max_tokens: int = 4096
    condenser_keep_recent: int = 6
    security_disabled: bool = False  # 关闭安全审查 (高级用户)
    pc_mobile_tool_injection: bool = False


@dataclass
class MemoryConfig:
    """跨会话记忆配置。"""

    enabled: bool = True
    rag_enabled: bool = True
    max_memories: int = 500
    relevance_threshold: float = 0.3
    inject_limit: int = 10


# ─── 环境变量映射 ────────────────────────────────────────────────────

_ENV_MAP: Dict[str, tuple[str, str, type]] = {
    # env_var → (section, field, type)
    "OPENCLAW_LLM_STRATEGY": ("llm", "strategy", str),
    "OPENCLAW_CLOUD_PRESET": ("llm", "cloud_preset", str),
    "LLM_CLOUD_API_KEY": ("llm", "cloud_api_key", str),
    "MODELSCOPE_API_KEY": ("llm", "cloud_api_key", str),
    "OPENAI_API_KEY": ("llm", "cloud_api_key", str),
    "DASHSCOPE_API_KEY": ("llm", "cloud_api_key", str),
    "LLM_CLOUD_MODEL": ("llm", "cloud_model", str),
    "LLM_CLOUD_BASE_URL": ("llm", "cloud_base_url", str),
    "OPENCLAW_LOCAL_MODEL": ("llm", "local_model", str),
    "OLLAMA_BASE_URL": ("llm", "local_base_url", str),
    "OPENCLAW_MAX_ITERATIONS": ("agent", "max_iterations", int),
    "OPENCLAW_TIMEOUT": ("agent", "timeout", int),
    "OPENCLAW_CONDENSER_MAX_TOKENS": ("agent", "condenser_max_tokens", int),
    "OPENCLAW_CONDENSER_KEEP_RECENT": ("agent", "condenser_keep_recent", int),
    "OPENCLAW_MEMORY_ENABLED": ("memory", "enabled", bool),
    "OPENCLAW_RAG_ENABLED": ("memory", "rag_enabled", bool),
    "OPENCLAW_MEMORY_MAX": ("memory", "max_memories", int),
    "OPENCLAW_SECURITY_DISABLED": ("agent", "security_disabled", bool),
    "OPENCLAW_PC_MOBILE_TOOL_INJECTION": (
        "agent",
        "pc_mobile_tool_injection",
        bool,
    ),
}

# 兼容旧 ConfigStore 的 flat key → (section, field) 映射
_FLAT_KEY_MAP: Dict[str, tuple[str, str]] = {
    "llm_strategy": ("llm", "strategy"),
    "cloud_preset": ("llm", "cloud_preset"),
    "cloud_api_key": ("llm", "cloud_api_key"),
    "cloud_model": ("llm", "cloud_model"),
    "cloud_base_url": ("llm", "cloud_base_url"),
    "max_iterations": ("agent", "max_iterations"),
    "timeout": ("agent", "timeout"),
    "condenser_max_tokens": ("agent", "condenser_max_tokens"),
    "condenser_keep_recent": ("agent", "condenser_keep_recent"),
    "memory_enabled": ("memory", "enabled"),
    "rag_enabled": ("memory", "rag_enabled"),
    "security_disabled": ("agent", "security_disabled"),
    "pc_mobile_tool_injection": ("agent", "pc_mobile_tool_injection"),
}


# ─── 统一配置类 ──────────────────────────────────────────────────────


class UnifiedConfig:
    """统一配置, 合并 YAML / JSON / 环境变量。

    兼容原 ConfigStore 的 get/update/get_all/get_raw 接口。
    """

    def __init__(
        self,
        yaml_path: Optional[Path] = None,
        json_path: Optional[Path] = None,
    ) -> None:
        self._yaml_path = yaml_path or _YAML_PATH
        self._json_path = json_path or _JSON_PATH
        self._lock = threading.Lock()

        self.llm = LLMConfig()
        self.agent = AgentConfig()
        self.memory = MemoryConfig()

        self._load()

    # ─── 加载 ────────────────────────────────────────────

    def _load(self) -> None:
        """按优先级加载: defaults → YAML → JSON → env。"""
        self._load_yaml()
        self._load_json()
        self._load_env()

    def _load_yaml(self) -> None:
        """从 llm_config.yaml 加载声明式配置。"""
        if not self._yaml_path.exists():
            return
        try:
            import yaml

            with open(self._yaml_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}

            # strategy
            if "strategy" in data:
                self.llm.strategy = data["strategy"]

            # local section
            local = data.get("local", {})
            if "base_url" in local:
                self.llm.local_base_url = local["base_url"]
            if "model" in local:
                self.llm.local_model = local["model"]
            if "timeout" in local:
                self.llm.local_timeout = int(local["timeout"])

            # cloud section
            cloud = data.get("cloud", {})
            if "preset" in cloud:
                self.llm.cloud_preset = cloud["preset"]
            if "timeout" in cloud:
                self.llm.cloud_timeout = int(cloud["timeout"])

            # agent section
            agent = data.get("agent", {})
            if "max_iterations" in agent:
                self.agent.max_iterations = int(agent["max_iterations"])

            # routing section
            routing = data.get("routing", {})
            if "auto_upgrade" in routing:
                self.llm.auto_upgrade = bool(routing["auto_upgrade"])
            if "auto_fallback" in routing:
                self.llm.auto_fallback = bool(routing["auto_fallback"])

            logger.info("已加载 YAML 配置: %s", self._yaml_path)
        except ImportError:
            logger.debug("PyYAML 未安装, 跳过 YAML 配置")
        except Exception as e:
            logger.warning("YAML 配置加载失败: %s", e)

    def _load_json(self) -> None:
        """从 runtime_config.json 加载运行时覆盖。"""
        if not self._json_path.exists():
            return
        try:
            with open(self._json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for flat_key, val in data.items():
                self._set_flat(flat_key, val)
            logger.info("已加载 JSON 配置: %s", self._json_path)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("JSON 配置加载失败: %s", e)

    def _load_env(self) -> None:
        """从环境变量加载最高优先级覆盖。"""
        for env_key, (section, field_name, typ) in _ENV_MAP.items():
            val = os.environ.get(env_key)
            if val is None:
                continue
            obj = getattr(self, section)
            try:
                if typ is bool:
                    bool_val = val.lower() in ("1", "true", "yes")
                    setattr(obj, field_name, bool_val)
                elif typ is int:
                    setattr(obj, field_name, int(val))
                else:
                    setattr(obj, field_name, val)
            except (ValueError, TypeError):
                pass

    # ─── 兼容 ConfigStore 接口 ───────────────────────────

    def get(self, key: str, default: Any = None) -> Any:
        """按 flat key 获取配置值。"""
        with self._lock:
            return self._get_flat(key, default)

    def get_raw(self, key: str, default: Any = None) -> Any:
        """获取原始值 (包含敏感信息)。"""
        return self.get(key, default)

    def get_all(self) -> Dict[str, Any]:
        """返回所有 flat 配置 (API Key 脱敏)。"""
        with self._lock:
            result: Dict[str, Any] = {}
            for flat_key in _FLAT_KEY_MAP:
                result[flat_key] = self._get_flat(flat_key)

            # API Key 脱敏
            api_key = result.get("cloud_api_key", "")
            if api_key:
                if len(api_key) > 8:
                    result["cloud_api_key_masked"] = api_key[:4] + "****" + api_key[-4:]
                else:
                    result["cloud_api_key_masked"] = "****"
                result["cloud_api_key_set"] = True
            else:
                result["cloud_api_key_masked"] = ""
                result["cloud_api_key_set"] = False
            result.pop("cloud_api_key", None)

            return result

    def update(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        """更新配置并持久化到 JSON 文件。"""
        with self._lock:
            for key, val in updates.items():
                if key not in _FLAT_KEY_MAP:
                    continue
                # 空字符串的 api_key 表示不修改
                if key == "cloud_api_key" and val == "":
                    continue
                self._set_flat(key, val)
            self._save_json()
        self._sync_to_env()
        return self.get_all()

    # ─── 内部辅助 ────────────────────────────────────────

    def _get_flat(self, key: str, default: Any = None) -> Any:
        mapping = _FLAT_KEY_MAP.get(key)
        if mapping is None:
            return default
        section, field_name = mapping
        obj = getattr(self, section)
        return getattr(obj, field_name, default)

    def _set_flat(self, key: str, val: Any) -> None:
        mapping = _FLAT_KEY_MAP.get(key)
        if mapping is None:
            return
        section, field_name = mapping
        obj = getattr(self, section)
        # 类型转换
        expected_type = type(getattr(obj, field_name))
        try:
            if expected_type is int:
                setattr(obj, field_name, int(val))
            elif expected_type is bool:
                if isinstance(val, str):
                    bool_val = val.lower() in ("1", "true", "yes")
                    setattr(obj, field_name, bool_val)
                else:
                    setattr(obj, field_name, bool(val))
            elif expected_type is float:
                setattr(obj, field_name, float(val))
            else:
                setattr(obj, field_name, val)
        except (ValueError, TypeError):
            pass

    def _save_json(self) -> None:
        """持久化到运行时 JSON 文件。"""
        data: Dict[str, Any] = {}
        for flat_key in _FLAT_KEY_MAP:
            data[flat_key] = self._get_flat(flat_key)
        try:
            self._json_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._json_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            logger.info("配置已保存: %s", self._json_path)
        except OSError as e:
            logger.error("配置保存失败: %s", e)

    def _sync_to_env(self) -> None:
        """将关键配置同步到环境变量, 使 create_llm_router 可用。"""
        env_sync = {
            "OPENCLAW_LLM_STRATEGY": self.llm.strategy,
            "OPENCLAW_CLOUD_PRESET": self.llm.cloud_preset,
            "LLM_CLOUD_MODEL": self.llm.cloud_model,
            "LLM_CLOUD_BASE_URL": self.llm.cloud_base_url,
            "OPENCLAW_MAX_ITERATIONS": str(self.agent.max_iterations),
            "OPENCLAW_PC_MOBILE_TOOL_INJECTION": str(
                self.agent.pc_mobile_tool_injection
            ).lower(),
        }
        for env_key, val in env_sync.items():
            if val:
                os.environ[env_key] = str(val)

        # API Key 需要根据 preset 设置到正确的环境变量
        api_key = self.llm.cloud_api_key
        if api_key:
            preset_env_map = {
                "openai": "OPENAI_API_KEY",
                "dashscope": "DASHSCOPE_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY",
                "modelscope": "MODELSCOPE_API_KEY",
            }
            env_key = preset_env_map.get(self.llm.cloud_preset, "LLM_CLOUD_API_KEY")
            os.environ[env_key] = api_key
            os.environ["LLM_CLOUD_API_KEY"] = api_key

    def to_dict(self) -> Dict[str, Any]:
        """导出完整配置为嵌套字典 (用于调试/日志)。"""
        from dataclasses import asdict

        return {
            "llm": asdict(self.llm),
            "agent": asdict(self.agent),
            "memory": asdict(self.memory),
        }


# ─── 全局单例 ────────────────────────────────────────────────────────

_global_config: Optional[UnifiedConfig] = None
_init_lock = threading.Lock()


def get_config() -> UnifiedConfig:
    """获取全局统一配置单例。"""
    global _global_config
    if _global_config is None:
        with _init_lock:
            if _global_config is None:
                _global_config = UnifiedConfig()
                _global_config._sync_to_env()
    return _global_config
