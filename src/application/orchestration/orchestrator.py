"""编排器 — 统一调度智能体的创建、任务分发和生命周期管理。"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.common.security.mtls import MTLSManager
from src.common.security.policy import SecurityPolicy
from src.domain.agent.task import Task, TaskResult, TaskStatus
from src.infrastructure.container.config import ContainerSecurityConfig
from src.infrastructure.container.engine import ContainerEngine

from .agent_task_orchestrator import AgentTaskOrchestrator

logger = logging.getLogger(__name__)


@dataclass
class Orchestrator:

    # 依赖注入：容器引擎、策略和 mTLS 管理器
    engine: ContainerEngine = field(default_factory=ContainerEngine)
    policy: SecurityPolicy = field(default_factory=lambda: SecurityPolicy.from_yaml())
    mtls: MTLSManager = field(default_factory=MTLSManager)
    agent_task_orchestrator: AgentTaskOrchestrator = field(
        default_factory=AgentTaskOrchestrator
    )
    # 私有：任务执行历史（用于审计或查询）
    _task_history: List[TaskResult] = field(default_factory=list, repr=False)

    # --- 主入口 ---

    def run_task(
        self,
        task: Task,
        security_config: Optional[ContainerSecurityConfig] = None,
        image: Optional[str] = None,
    ) -> TaskResult:
        """
        安全地执行一个任务:
          前置检查 → 创建容器(含证书) → 挂载授权目录 → 执行 → 收集结果 → 清理
        """
        session_id = uuid.uuid4().hex[:16]
        task.status = TaskStatus.RUNNING
        logger.info("[%s] 开始: %s", task.task_id, task.description)

        ok, reason = self.policy.check_command(task.command)
        if not ok:
            return self._fail(task, reason)

        if task.agent_type == "host":
            return self._run_host(task)
        if task.agent_type == "host_codeact":
            return self._run_host_codeact(task)

        ok_mount, mount_err = self._authorize_mounts(task.mount_requests)
        if not ok_mount:
            return self._fail(task, str(mount_err))

        task.env.update(self._build_runtime_env(session_id, task.llm_strategy))

        try:
            self.engine.create(
                session_id=session_id,
                security_config=security_config,
                image=image,
                env=task.env,
                command="sleep infinity",
            )
        except Exception as e:
            return self._fail(task, f"容器创建失败: {e}")

        try:
            if task.agent_type == "codeact":
                exit_code, output = self._run_codeact(session_id, task)
            elif task.agent_class:
                task_payload = json.dumps(
                    {"command": task.command, "params": task.task_params},
                    ensure_ascii=False,
                )
                exit_code, output = self.engine.exec_command(
                    session_id=session_id,
                    command=[
                        "python",
                        "-m",
                        "src.domain.agent.runtime.runner",
                        task.agent_class,
                        task_payload,
                    ],
                    timeout=task.timeout,
                )
            else:
                exit_code, output = self.engine.exec_command(
                    session_id=session_id,
                    command=["sh", "-c", task.command],
                    timeout=task.timeout,
                )
        except TimeoutError:
            self.engine.destroy(session_id)
            self.engine.mount_manager.clear()
            return self._fail(task, f"任务执行超时 ({task.timeout}s)")
        except Exception as e:
            self.engine.destroy(session_id)
            self.engine.mount_manager.clear()
            return self._fail(task, f"命令执行失败: {e}")

        self.engine.destroy(session_id)
        self.engine.mount_manager.clear()
        status = TaskStatus.SUCCESS if exit_code == 0 else TaskStatus.FAILED
        error = "" if exit_code == 0 else f"命令退出码: {exit_code}"
        return self._finish(
            task, TaskResult(task.task_id, status, exit_code, output, error)
        )

    # --- 批量执行 ---

    def run_tasks(self, tasks: List[Task], **kwargs: Any) -> List[TaskResult]:
        """顺序执行多个任务 (未来可改为并行)。"""
        return [self.run_task(t, **kwargs) for t in tasks]

    # --- 资源清理 ---

    def shutdown(self) -> None:
        """销毁所有容器并清理网络。"""
        self.engine.destroy_all()
        self.engine.network_manager.cleanup_network()
        logger.info("编排器已关闭, 所有资源已清理")

    # --- 查询 ---

    @property
    def history(self) -> List[TaskResult]:
        return list(self._task_history)

    # --- 内部 ---

    def _run_codeact(self, session_id: str, task: Task) -> tuple[int, str]:
        return self.agent_task_orchestrator.run_container_codeact(
            engine=self.engine,
            session_id=session_id,
            task=task,
        )

    def _run_host_codeact(self, task: Task) -> TaskResult:
        exit_code, output = self.agent_task_orchestrator.run_host_codeact(task)
        status = TaskStatus.SUCCESS if exit_code == 0 else TaskStatus.FAILED
        error = "" if exit_code == 0 else "Host CodeAct 执行失败"
        return self._finish(
            task, TaskResult(task.task_id, status, exit_code, output, error)
        )

    def _run_host(self, task: Task) -> TaskResult:
        r = self.agent_task_orchestrator.run_host_command(task)
        exit_code, output = r["exit_code"], r["output"]
        if exit_code == 0:
            status, err, out = TaskStatus.SUCCESS, "", output
        elif exit_code == -1 and output.startswith("[拒绝执行]"):
            status, err, out = TaskStatus.BLOCKED, output, ""
        else:
            status, err, out = TaskStatus.FAILED, f"命令退出码: {exit_code}", output
        return self._finish(task, TaskResult(task.task_id, status, exit_code, out, err))

    def _fail(self, task: Task, reason: str) -> TaskResult:
        task.status = TaskStatus.BLOCKED
        result = TaskResult(
            task_id=task.task_id, status=TaskStatus.BLOCKED, error=reason
        )
        self._task_history.append(result)
        logger.warning("[%s] 任务被阻断: %s", task.task_id, reason)
        return result

    def _finish(self, task: Task, result: TaskResult) -> TaskResult:
        task.status = result.status
        self._task_history.append(result)
        logger.info(
            "[%s] %s (exit=%d)", task.task_id, result.status.value, result.exit_code
        )
        return result

    def _authorize_mounts(
        self, mount_requests: List[Dict[str, str]]
    ) -> tuple[bool, str | None]:
        """校验并申请挂载权限；返回 (ok, error_reason)。"""
        for mr in mount_requests:
            try:
                req = self.engine.mount_manager.request_mount(
                    host_path=mr["host_path"],
                    container_path=mr.get("container_path", "/workspace"),
                    mode=mr.get("mode", "ro"),
                )
                self.engine.mount_manager.approve(req)
            except (FileNotFoundError, PermissionError) as exc:
                return False, str(exc)
        return True, None

    def _build_runtime_env(self, session_id: str, llm_strategy: str) -> Dict[str, str]:
        """签发运行时证书并构建注入到容器的环境变量。"""
        cert_bundle = self.mtls.issue_cert(f"agent-{session_id[:8]}")
        cert_dir = self.mtls.cert_dir / session_id
        cert_bundle.write_to_dir(cert_dir, prefix="agent-")
        return {
            "OPENCLAW_CERT": "/certs/agent-cert.pem",
            "OPENCLAW_KEY": "/certs/agent-key.pem",
            "OPENCLAW_CA": "/certs/agent-ca.pem",
            "OPENCLAW_SESSION_ID": session_id,
            "OPENCLAW_LLM_STRATEGY": llm_strategy,
        }


class HostCodeActSession:
    """多轮 Host CodeAct 对话会话，保持 Agent 实例和事件流跨轮次存活。"""

    def __init__(
        self,
        llm_strategy: str = "cloud_only",
        timeout: int = 60,
        max_iterations: Optional[int] = None,
        condenser_max_tokens: Optional[int] = None,
        condenser_keep_recent: Optional[int] = None,
        extra_tools: Optional[list] = None,
    ) -> None:
        import os
        from pathlib import Path

        from src.domain.agent.base import AgentContext
        from src.domain.agent.codeact import (
            DEFAULT_MAX_ITERATIONS,
            HOST_SYSTEM_PROMPT,
            CodeActAgent,
        )
        from src.domain.agent.runtime.runner import create_llm_router
        from src.infrastructure.tools.base import ToolRegistry
        from src.infrastructure.tools.browser import BrowserTool
        from src.infrastructure.tools.file_view import FileViewTool
        from src.infrastructure.tools.git_tool import GitTool
        from src.infrastructure.tools.host_bash import HostBashTool
        from src.infrastructure.tools.host_file import (
            HostFileEditTool,
            HostFileReadTool,
        )
        from src.infrastructure.tools.str_replace import StrReplaceTool

        # 加载 vision 配置供 BrowserTool 使用
        _vision_config = None
        try:
            import yaml as _yaml

            from src import get_project_root
            from src.domain.mobile.config import VisionModelConfig

            _vcfg_path = get_project_root() / "configs" / "mobile_config.yaml"
            if _vcfg_path.is_file():
                with open(_vcfg_path, "r", encoding="utf-8") as _f:
                    _mcfg = _yaml.safe_load(_f) or {}
                _vision_config = VisionModelConfig.from_dict(_mcfg.get("vision", {}))
        except Exception as _exc:
            logger.debug("加载 vision_config 失败: %s", _exc)

        self._turn_count = 0
        self._llm_strategy = llm_strategy
        self._max_iterations = max_iterations or DEFAULT_MAX_ITERATIONS

        old_strategy = os.environ.get("OPENCLAW_LLM_STRATEGY")
        os.environ["OPENCLAW_LLM_STRATEGY"] = llm_strategy

        try:
            # 构建宿主机工具注册表 — 注册所有本地兼容工具
            host_tool = HostBashTool(timeout=timeout)
            host_tool.name = "bash"
            host_tool.description = "在宿主机上执行受限的 shell 命令 (受白名单保护)"

            registry = ToolRegistry()
            registry.register(host_tool)
            registry.register(HostFileReadTool())
            registry.register(HostFileEditTool())
            registry.register(StrReplaceTool())
            registry.register(FileViewTool())
            registry.register(GitTool())
            registry.register(
                BrowserTool(
                    vision_config=_vision_config,
                )
            )

            # 尝试注册 Jupyter 工具 (依赖 jupyter_client，可能未安装)
            try:
                from src.infrastructure.tools.jupyter_tool import JupyterTool

                registry.register(JupyterTool())
            except ImportError:
                logger.debug("jupyter_client 未安装, 跳过 JupyterTool 注册")

            # 自动注入 MCP 工具
            self._mcp_manager = None
            try:
                from src.infrastructure.mcp.manager import MCPManager
                from src.infrastructure.mcp.tool_adapter import register_mcp_tools

                self._mcp_manager = MCPManager()
                self._mcp_manager.auto_start()
                # 将所有运行中 MCP Server 的工具注册到 ToolRegistry
                for name_key, instance in self._mcp_manager._instances.items():
                    if instance.client.is_running:
                        registered = register_mcp_tools(
                            instance.client,
                            registry,
                        )
                        if registered:
                            logger.info(
                                "MCP 工具已注入: %s → %s",
                                name_key,
                                registered,
                            )
            except Exception as e:
                logger.warning("MCP 工具自动注入失败 (非致命): %s", e)

            # 注册外部传入的额外工具 (如 MobileTool)
            if extra_tools:
                for tool in extra_tools:
                    registry.register(tool)
                    logger.info("额外工具已注册: %s", tool.name)

            session_id = uuid.uuid4().hex[:16]
            ctx = AgentContext(
                session_id=session_id,
                workspace=Path.cwd(),
            )

            self._agent = CodeActAgent(
                context=ctx,
                system_prompt=HOST_SYSTEM_PROMPT,
                max_iterations=self._max_iterations,
                condenser_max_tokens=condenser_max_tokens,
                condenser_keep_recent=condenser_keep_recent,
            )
            self._agent.llm = create_llm_router()
            self._agent.tool_registry = registry
        finally:
            if old_strategy is not None:
                os.environ["OPENCLAW_LLM_STRATEGY"] = old_strategy
            elif "OPENCLAW_LLM_STRATEGY" in os.environ:
                del os.environ["OPENCLAW_LLM_STRATEGY"]

        logger.info(
            "Host CodeAct 会话已创建 (session=%s, tools=%d)",
            session_id,
            len(registry),
        )

    def chat(self, message: str) -> Dict[str, Any]:
        """发送消息，返回 Agent 执行结果 (含 output, iterations 等)。"""
        import os

        self._turn_count += 1
        logger.info("会话第 %d 轮对话: %s", self._turn_count, message[:80])

        old_strategy = os.environ.get("OPENCLAW_LLM_STRATEGY")
        os.environ["OPENCLAW_LLM_STRATEGY"] = self._llm_strategy

        try:
            result = self._agent.chat_turn(message)
        finally:
            if old_strategy is not None:
                os.environ["OPENCLAW_LLM_STRATEGY"] = old_strategy
            elif "OPENCLAW_LLM_STRATEGY" in os.environ:
                del os.environ["OPENCLAW_LLM_STRATEGY"]

        return result

    @property
    def turn_count(self) -> int:
        return self._turn_count

    @property
    def event_count(self) -> int:
        return len(self._agent.event_stream)

    def close(self) -> None:
        if self._mcp_manager:
            try:
                self._mcp_manager.shutdown()
            except Exception:
                pass
        logger.info("Host CodeAct 会话已关闭 (共 %d 轮对话)", self._turn_count)
