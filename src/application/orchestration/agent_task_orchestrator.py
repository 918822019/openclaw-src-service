"""Agent 任务编排服务。"""

from __future__ import annotations

import json as _json
import os
import uuid
from pathlib import Path
from typing import Any, Dict, Tuple


class AgentTaskOrchestrator:
    """封装 CodeAct / Host 执行细节，降低 Orchestrator 复杂度。"""

    def run_container_codeact(
        self, engine: Any, session_id: str, task: Any
    ) -> Tuple[int, str]:
        from src.domain.agent.base import AgentContext
        from src.domain.agent.codeact import CodeActAgent
        from src.domain.agent.runtime.runner import create_llm_router
        from src.infrastructure.tools.base import ToolRegistry
        from src.infrastructure.tools.bash import BashTool
        from src.infrastructure.tools.browser import BrowserTool
        from src.infrastructure.tools.file_edit import FileEditTool
        from src.infrastructure.tools.file_read import FileReadTool

        _vision_config = self._load_vision_config()

        old_strategy = os.environ.get("OPENCLAW_LLM_STRATEGY")
        os.environ["OPENCLAW_LLM_STRATEGY"] = task.llm_strategy

        try:
            registry = ToolRegistry()
            registry.register(BashTool(engine=engine))
            registry.register(FileEditTool(engine=engine))
            registry.register(FileReadTool(engine=engine))
            registry.register(
                BrowserTool(
                    vision_config=_vision_config,
                )
            )

            extra_tools = getattr(task, "extra_tools", None)
            if extra_tools:
                for tool in extra_tools:
                    registry.register(tool)

            ctx = AgentContext(
                session_id=session_id,
                workspace=Path("/workspace"),
            )
            agent = CodeActAgent(context=ctx)
            agent.llm = create_llm_router()
            agent.tool_registry = registry

            result = agent.run(
                {
                    "command": task.command,
                    "params": task.task_params,
                }
            )
            output = _json.dumps(result, ensure_ascii=False)
            exit_code = 0 if result.get("status") == "success" else 1
            return exit_code, output
        finally:
            self._restore_llm_strategy(old_strategy)

    def run_host_codeact(self, task: Any) -> Tuple[int, str]:
        from src.domain.agent.base import AgentContext
        from src.domain.agent.codeact import HOST_SYSTEM_PROMPT, CodeActAgent
        from src.domain.agent.runtime.runner import create_llm_router
        from src.infrastructure.tools.base import ToolRegistry
        from src.infrastructure.tools.browser import BrowserTool
        from src.infrastructure.tools.host_bash import HostBashTool

        _vision_config = self._load_vision_config()

        session_id = uuid.uuid4().hex[:16]
        old_strategy = os.environ.get("OPENCLAW_LLM_STRATEGY")
        os.environ["OPENCLAW_LLM_STRATEGY"] = task.llm_strategy

        try:
            host_tool = HostBashTool(timeout=task.timeout)
            host_tool.name = "bash"
            host_tool.description = "在宿主机上执行受限的 shell 命令 (受白名单保护)"

            registry = ToolRegistry()
            registry.register(host_tool)
            registry.register(
                BrowserTool(
                    vision_config=_vision_config,
                )
            )

            extra_tools = getattr(task, "extra_tools", None)
            if extra_tools:
                for tool in extra_tools:
                    registry.register(tool)

            ctx = AgentContext(session_id=session_id, workspace=Path.cwd())
            agent = CodeActAgent(context=ctx, system_prompt=HOST_SYSTEM_PROMPT)
            agent.llm = create_llm_router()
            agent.tool_registry = registry

            result = agent.run(
                {
                    "command": task.command,
                    "params": task.task_params,
                }
            )
            output = _json.dumps(result, ensure_ascii=False)
            exit_code = 0 if result.get("status") == "success" else 1
            return exit_code, output
        except Exception as exc:
            return 1, str(exc)
        finally:
            self._restore_llm_strategy(old_strategy)

    def run_host_command(self, task: Any) -> Dict[str, Any]:
        from src.infrastructure.tools.host_bash import HostBashTool

        tool = HostBashTool(timeout=task.timeout)
        return tool.execute({"command": task.command})

    @staticmethod
    def _load_vision_config() -> Any:
        """从 mobile_config.yaml 加载视觉模型配置。"""
        try:
            import yaml as _yaml

            from src import get_project_root
            from src.domain.mobile.config import VisionModelConfig

            _p = get_project_root() / "configs" / "mobile_config.yaml"
            if _p.is_file():
                with open(_p, "r", encoding="utf-8") as _f:
                    _d = _yaml.safe_load(_f) or {}
                return VisionModelConfig.from_dict(_d.get("vision", {}))
        except Exception:
            pass
        return None

    @staticmethod
    def _restore_llm_strategy(old_strategy: str | None) -> None:
        if old_strategy is not None:
            os.environ["OPENCLAW_LLM_STRATEGY"] = old_strategy
        elif "OPENCLAW_LLM_STRATEGY" in os.environ:
            del os.environ["OPENCLAW_LLM_STRATEGY"]
