"""
FastAPI Agent Server — 将 OpenClaw-W 编排器暴露为 REST API。

端点:
  POST   /api/tasks              提交任务
  GET    /api/tasks/{task_id}    查询任务状态/结果
  GET    /api/tasks              列出任务历史
  GET    /api/tasks/{task_id}/events  获取事件流 (SSE)
  GET    /api/models             列出可用 LLM 模型
  GET    /health                 健康检查

启动方式:
    uvicorn common.server.app:app --host 0.0.0.0 --port 8000
    兼容旧入口: uvicorn server.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from src import get_project_root as _get_project_root

_PROJECT_ROOT = _get_project_root()

# 集中式日志配置: 控制台 + 自动轮转文件 (支持 OPENCLAW_LOG_LEVEL 环境变量)
from src.common.config.logging_setup import setup_logging as _setup_logging

_log_level = os.environ.get("OPENCLAW_LOG_LEVEL", "INFO").upper()
_level_map = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
}
_setup_logging(component="server", level=_level_map.get(_log_level, logging.INFO))

logger = logging.getLogger(__name__)


def _is_pc_mobile_tool_injection_enabled() -> bool:
    """PC 会话是否允许自动注入 mobile 工具。

    默认关闭，避免主链路任务误命中 mobile 执行路径。
    可通过以下方式显式开启:
      1) 环境变量 OPENCLAW_PC_MOBILE_TOOL_INJECTION=true
      2) runtime_config.json: pc_mobile_tool_injection=true
    """

    env_val = str(os.environ.get("OPENCLAW_PC_MOBILE_TOOL_INJECTION", "")).strip()
    if env_val:
        return env_val.lower() in {"1", "true", "yes", "on"}

    try:
        cfg_val = get_config().get("pc_mobile_tool_injection", False)
        if isinstance(cfg_val, bool):
            return cfg_val
        return str(cfg_val).strip().lower() in {"1", "true", "yes", "on"}
    except Exception:
        return False


try:
    from fastapi import (
        Depends,
        FastAPI,
        Header,
        HTTPException,
        Query,
        WebSocket,
        WebSocketDisconnect,
    )
    from fastapi.responses import FileResponse, StreamingResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel, Field
except ImportError as _e:
    raise ImportError("FastAPI 未安装, 请运行: pip install 'fastapi[standard]'") from _e

from src.application.orchestration.market_facade import MarketApplicationFacade
from src.application.orchestration.orchestrator import Orchestrator, Task
from src.common.config.unified import get_config
from src.domain.agent.market import get_agent_market_store
from src.infrastructure.mcp.manager import get_mcp_manager
from src.infrastructure.mcp.market import get_mcp_market_store
from src.infrastructure.skills.hub_client import get_clawhub_client
from src.infrastructure.skills.installer import SkillInstaller
from src.infrastructure.skills.registry import get_skill_registry

from .auth import User, get_auth_store, is_auth_enabled
from .persistence import get_session_store
from .session_manager import SessionManager

# ─── Pydantic 请求/响应模型 ───────────────────────────────────────────


class TaskRequest(BaseModel):
    """任务提交请求体。"""

    command: str = Field(..., description="要执行的任务命令/描述")
    agent_type: str = Field("shell", description="执行模式: shell / agent / codeact")
    agent_class: Optional[str] = Field(None, description="自定义 Agent 类路径")
    timeout: int = Field(60, ge=1, le=3600, description="超时秒数")
    llm_strategy: str = Field("local_first", description="LLM 路由策略")
    mount_requests: List[Dict[str, str]] = Field(default_factory=list)
    env: Dict[str, str] = Field(default_factory=dict)
    task_params: Dict[str, Any] = Field(default_factory=dict)


class TaskResponse(BaseModel):
    """任务状态响应体。"""

    task_id: str
    status: str
    exit_code: int = -1
    output: str = ""
    error: str = ""


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = ""


class MarketImportRepoRequest(BaseModel):
    repo_url: str = Field(
        ...,
        description="GitHub 仓库 URL，如 https://github.com/owner/repo",
    )
    kind: str = Field(
        "auto",
        description="导入类型: auto/skill/agent/both",
    )
    auto_install: bool = Field(
        True,
        description="是否自动安装 skill / 注册 agent",
    )


# ─── 任务管理器 (异步任务追踪) ────────────────────────────────────────


@dataclass
class ManagedTask:
    task_id: str
    request: Dict[str, Any]
    status: str = "pending"
    result: Optional[Dict[str, Any]] = None
    events: List[Dict[str, Any]] = field(default_factory=list)


class TaskManager:
    """在后台线程池中运行编排器任务并追踪状态。"""

    def __init__(self) -> None:
        self._tasks: Dict[str, ManagedTask] = {}
        self._orchestrator: Optional[Orchestrator] = None
        self._extra_tools_provider: Optional[Callable[[], Optional[List[Any]]]] = None

    def set_extra_tools_provider(
        self,
        provider: Optional[Callable[[], Optional[List[Any]]]],
    ) -> None:
        self._extra_tools_provider = provider

    @property
    def orchestrator(self) -> Orchestrator:
        if self._orchestrator is None:
            self._orchestrator = Orchestrator()
        return self._orchestrator

    async def submit(self, req: TaskRequest) -> str:
        task_id = f"api-{uuid.uuid4().hex[:12]}"
        managed = ManagedTask(task_id=task_id, request=req.model_dump())
        self._tasks[task_id] = managed

        loop = asyncio.get_event_loop()
        loop.run_in_executor(None, self._execute, task_id, req)
        return task_id

    def _execute(self, task_id: str, req: TaskRequest) -> None:
        managed = self._tasks[task_id]
        managed.status = "running"

        extra_tools: Optional[List[Any]] = None
        if self._extra_tools_provider is not None:
            try:
                extra_tools = self._extra_tools_provider()
            except Exception as e:
                logger.debug("解析额外工具失败: %s", e)

        task = Task(
            task_id=task_id,
            description=req.command,
            command=req.command,
            agent_class=req.agent_class,
            agent_type=req.agent_type,
            task_params=req.task_params,
            mount_requests=req.mount_requests,
            env=req.env,
            timeout=req.timeout,
            llm_strategy=req.llm_strategy,
            extra_tools=extra_tools,
        )

        try:
            result = self.orchestrator.run_task(task)
            managed.result = {
                "task_id": result.task_id,
                "status": result.status.value,
                "exit_code": result.exit_code,
                "output": result.output,
                "error": result.error,
            }
            managed.status = result.status.value
        except Exception as e:
            logger.exception("任务执行异常: %s", task_id)
            managed.status = "failed"
            managed.result = {
                "task_id": task_id,
                "status": "failed",
                "exit_code": -1,
                "output": "",
                "error": str(e),
            }

    def get(self, task_id: str) -> Optional[ManagedTask]:
        return self._tasks.get(task_id)

    def list_all(self) -> List[Dict[str, Any]]:
        return [
            {"task_id": t.task_id, "status": t.status} for t in self._tasks.values()
        ]

    def shutdown(self) -> None:
        if self._orchestrator:
            self._orchestrator.shutdown()
            self._orchestrator = None


_task_manager = TaskManager()
_session_manager = SessionManager()
_config_store = get_config()
_mcp_market = get_mcp_market_store()
_mcp_manager = get_mcp_manager()
_agent_market = get_agent_market_store()
_skill_registry_global = get_skill_registry()
_skill_installer_global = SkillInstaller()
_market_app = MarketApplicationFacade(
    _mcp_market,
    _mcp_manager,
    _agent_market,
    _skill_registry_global,
    _skill_installer_global,
    skill_hub_client=get_clawhub_client(),
)


def create_app() -> FastAPI:
    from contextlib import asynccontextmanager

    from src import get_project_root
    from src.infrastructure.llm.cloud_provider import PRESETS

    web_dist = get_project_root() / "web" / "dist"

    def _resolve_mobile_vlm_config() -> Dict[str, str]:
        """解析并返回当前 PC 会话应下发给手机端的 VLM 配置。"""
        try:
            cfg = get_config()
            llm_cfg = cfg.llm

            preset = str(llm_cfg.cloud_preset or "").strip().lower()
            preset_cfg = PRESETS.get(preset, {}) if preset else {}

            model = (
                str(llm_cfg.cloud_model or "").strip()
                or str(preset_cfg.get("default_model", "")).strip()
            )
            base_url = (
                str(llm_cfg.cloud_base_url or "").strip()
                or str(preset_cfg.get("base_url", "")).strip()
            )

            api_key = str(llm_cfg.cloud_api_key or "").strip()
            if not api_key:
                preset_env_key = str(preset_cfg.get("env_key", "")).strip()
                if preset_env_key:
                    api_key = str(os.environ.get(preset_env_key, "")).strip()
                if not api_key:
                    api_key = str(os.environ.get("LLM_CLOUD_API_KEY", "")).strip()

            return {
                "api_key": api_key,
                "base_url": base_url,
                "model": model,
            }
        except Exception as e:
            logger.warning("解析 mobile VLM 配置失败，将回退 APK 本地配置: %s", e)
            return {"api_key": "", "base_url": "", "model": ""}

    async def _forward_event(ws: WebSocket, event: dict) -> None:
        kind = event.get("kind", "")
        if kind == "stream":
            await ws.send_json({"type": "stream", "content": event["data"]["content"]})
        elif kind == "stream_end":
            await ws.send_json({"type": "stream_end"})
        else:
            action_type = event.get("data", {}).get("action_type", "")
            if action_type == "confirm":
                await ws.send_json(
                    {
                        "type": "confirm_request",
                        "message": event["data"].get("message", ""),
                        "pending_action": event["data"].get("pending_action"),
                    }
                )
            else:
                await ws.send_json({"type": "event", "event": event})

    def _resolve_mobile_tools_for_pc_session() -> Optional[List[Any]]:
        try:
            from src.domain.mobile.device import DeviceInfo
            from src.domain.mobile.tool import MobileTool

            class _UnavailableMobileDevice:
                def __init__(self, reason: str) -> None:
                    self._reason = reason

                @property
                def device_type(self) -> str:
                    return "android"

                @property
                def connected(self) -> bool:
                    return False

                def connect(self) -> bool:
                    return False

                def disconnect(self) -> None:
                    return None

                def get_info(self) -> DeviceInfo:
                    return DeviceInfo(
                        serial="unavailable",
                        device_type="android",
                        model="Unavailable",
                        brand="OpenClaw",
                        android_version="",
                        sdk_version=0,
                        screen_width=0,
                        screen_height=0,
                        density=0,
                        status=f"unavailable: {self._reason}",
                    )

                def execute_task(
                    self, description: str, **kwargs: Any
                ) -> Dict[str, Any]:
                    return {
                        "error": (
                            "手机链路当前不可用: "
                            f"{self._reason}. "
                            "请确认 mobile relay/平台桥接已启动后重试。"
                        )
                    }

                async def execute_task_async(
                    self,
                    description: str,
                    **kwargs: Any,
                ) -> Dict[str, Any]:
                    return self.execute_task(description, **kwargs)

                def screenshot(self) -> bytes:
                    raise RuntimeError("手机链路当前不可用，无法截图。")

                def get_screen_size(self) -> tuple[int, int]:
                    return (0, 0)

            from src.domain.mobile.device import HttpMobileDevice
            from src.domain.mobile.relay import get_internal_mobile_relay

            relay = get_internal_mobile_relay()
            if relay is None:
                reason = "internal relay 不可用"
                logger.warning("PC 会话注入 mobile 占位工具: %s", reason)
                return [MobileTool(device=_UnavailableMobileDevice(reason))]

            loop = None
            try:
                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = None

            fallback_tool = MobileTool(device=HttpMobileDevice(relay, loop=loop))
            vlm_cfg = _resolve_mobile_vlm_config()
            fallback_tool.set_vlm_config(
                api_key=vlm_cfg.get("api_key", ""),
                base_url=vlm_cfg.get("base_url", ""),
                model=vlm_cfg.get("model", ""),
            )
            logger.info(
                (
                    "PC 会话注入 mobile 工具: 来源 internal relay (%s), "
                    "mobile_vlm_model=%s"
                ),
                relay.target_label,
                (vlm_cfg.get("model", "") or "<apk-local-default>"),
            )
            return [fallback_tool]
        except Exception as e:
            logger.warning("解析 MobileTool 失败，注入占位工具: %s", e)
            try:
                from src.domain.mobile.device import DeviceInfo
                from src.domain.mobile.tool import MobileTool

                class _SafeUnavailableMobileDevice:
                    @property
                    def device_type(self) -> str:
                        return "android"

                    @property
                    def connected(self) -> bool:
                        return False

                    def connect(self) -> bool:
                        return False

                    def disconnect(self) -> None:
                        return None

                    def get_info(self) -> DeviceInfo:
                        return DeviceInfo(
                            serial="unavailable",
                            device_type="android",
                            model="Unavailable",
                            brand="OpenClaw",
                            android_version="",
                            sdk_version=0,
                            screen_width=0,
                            screen_height=0,
                            density=0,
                            status="unavailable: init failure",
                        )

                    def execute_task(
                        self,
                        description: str,
                        **kwargs: Any,
                    ) -> Dict[str, Any]:
                        return {"error": "手机链路初始化失败，请检查服务日志。"}

                    async def execute_task_async(
                        self,
                        description: str,
                        **kwargs: Any,
                    ) -> Dict[str, Any]:
                        return self.execute_task(description, **kwargs)

                    def screenshot(self) -> bytes:
                        raise RuntimeError("手机链路初始化失败，无法截图。")

                    def get_screen_size(self) -> tuple[int, int]:
                        return (0, 0)

                return [MobileTool(device=_SafeUnavailableMobileDevice())]
            except Exception:
                return None
        return None

    _task_manager.set_extra_tools_provider(_resolve_mobile_tools_for_pc_session)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        _mcp_manager.auto_start()
        yield
        _task_manager.shutdown()
        _session_manager.shutdown()
        _mcp_manager.shutdown()

    app = FastAPI(
        title="OpenClaw-W Agent Server",
        description="安全容器化 AI 智能体 REST API",
        version="0.1.0",
        lifespan=lifespan,
    )

    async def _get_current_user(
        authorization: Optional[str] = Header(None),
    ) -> Optional[User]:
        if not is_auth_enabled():
            return None
        if not authorization:
            raise HTTPException(status_code=401, detail="缺少 Authorization header")
        token = authorization
        if token.lower().startswith("bearer "):
            token = token[7:].strip()
        auth_store = get_auth_store()
        user = auth_store.authenticate(token)
        if not user:
            raise HTTPException(status_code=401, detail="无效的 API Key")
        if not auth_store.check_rate_limit(user):
            raise HTTPException(status_code=429, detail="请求过于频繁")
        return user

    async def _optional_auth(
        authorization: Optional[str] = Header(None),
    ) -> Optional[User]:
        if not is_auth_enabled():
            return None
        return await _get_current_user(authorization)

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        from src import __version__

        return HealthResponse(status="ok", version=__version__)

    @app.websocket("/ws/chat")
    async def ws_chat(ws: WebSocket):
        await ws.accept()

        requested_session_id = (ws.query_params.get("session_id") or "").strip()
        session = None
        if requested_session_id:
            session = _session_manager.resume_session(requested_session_id)

        if session is None:
            session = _session_manager.create_session(
                llm_strategy=str(_config_store.get("llm_strategy", "cloud_only")),
                timeout=int(_config_store.get("timeout", 60)),
                max_iterations=_config_store.get("max_iterations"),
                condenser_max_tokens=_config_store.get("condenser_max_tokens"),
                condenser_keep_recent=_config_store.get("condenser_keep_recent"),
                extra_tools=_resolve_mobile_tools_for_pc_session(),
            )
            resumed = False
        else:
            resumed = True

        await ws.send_json(
            {
                "type": "connected",
                "session_id": session.session_id,
                "resumed": resumed,
            }
        )

        try:
            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                except Exception:
                    continue

                mtype = msg.get("type")
                if mtype == "ping":
                    await ws.send_json({"type": "pong"})
                    continue

                if mtype == "confirm_response":
                    approved = bool(msg.get("approved", False))
                    agent = session.agent
                    if agent is not None:
                        try:
                            agent.resume_from_confirm(approved)
                        except Exception as e:
                            await ws.send_json(
                                {"type": "error", "message": f"确认失败: {e}"}
                            )
                    continue

                if mtype != "chat":
                    continue

                content = (msg.get("content") or "").strip()
                if not content:
                    continue

                await ws.send_json({"type": "status", "status": "thinking"})

                async def _pump_events(stop_flag: asyncio.Event):
                    while not stop_flag.is_set():
                        ev = await session.get_event(timeout=0.1)
                        if ev is not None:
                            await _forward_event(ws, ev)

                stop_flag = asyncio.Event()
                pump_task = asyncio.create_task(_pump_events(stop_flag))

                try:
                    result = await session.chat(content)
                except Exception as e:
                    await ws.send_json({"type": "error", "message": str(e)})
                    result = None
                finally:
                    stop_flag.set()
                    await pump_task

                for ev in session.drain_events():
                    await _forward_event(ws, ev)

                if result is not None:
                    await ws.send_json({"type": "result", "data": result})

                await ws.send_json({"type": "status", "status": "idle"})

        except WebSocketDisconnect:
            pass
        finally:
            _session_manager.schedule_session_cleanup(session.session_id)

    @app.get("/api/sessions")
    async def list_sessions(limit: int = 50) -> List[Dict[str, Any]]:
        store = get_session_store()
        return store.list_sessions(limit=limit)

    @app.get("/api/sessions/{session_id}/messages")
    async def session_messages(session_id: str) -> List[Dict[str, Any]]:
        store = get_session_store()
        session = store.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="会话不存在")
        return store.get_messages(session_id)

    @app.post("/api/tasks", response_model=TaskResponse, status_code=202)
    async def submit_task(
        req: TaskRequest, user: Optional[User] = Depends(_optional_auth)
    ) -> TaskResponse:
        task_id = await _task_manager.submit(req)
        return TaskResponse(task_id=task_id, status="pending")

    @app.get("/api/tasks/{task_id}", response_model=TaskResponse)
    async def get_task(task_id: str) -> TaskResponse:
        managed = _task_manager.get(task_id)
        if not managed:
            raise HTTPException(status_code=404, detail="任务不存在")
        if managed.result:
            return TaskResponse(**managed.result)
        return TaskResponse(task_id=task_id, status=managed.status)

    @app.get("/api/tasks")
    async def list_tasks() -> List[Dict[str, Any]]:
        return _task_manager.list_all()

    @app.get("/api/tasks/{task_id}/events")
    async def task_events(task_id: str) -> StreamingResponse:
        managed = _task_manager.get(task_id)
        if not managed:
            raise HTTPException(status_code=404, detail="任务不存在")

        async def event_generator():
            last_idx = 0
            while True:
                events = managed.events[last_idx:]
                for ev in events:
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                    last_idx += 1
                if managed.status in ("success", "failed", "blocked"):
                    yield f"data: {json.dumps({'type': 'done', 'status': managed.status}, ensure_ascii=False)}\n\n"
                    break
                await asyncio.sleep(0.5)

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    @app.get("/api/models")
    async def list_models() -> Dict[str, Any]:
        from src.infrastructure.llm.cloud_provider import PRESETS

        models = {"cloud_presets": list(PRESETS.keys())}
        try:
            from src.infrastructure.llm.local_provider import LocalProvider

            local = LocalProvider()
            if local.is_available():
                models["local"] = local.list_models()
        except Exception:
            pass
        return models

    @app.get("/api/config")
    async def get_config_api() -> Dict[str, Any]:
        return _config_store.get_all()

    @app.post("/api/config")
    async def update_config(
        body: Dict[str, Any], user: Optional[User] = Depends(_optional_auth)
    ) -> Dict[str, Any]:
        return _config_store.update(body)

    @app.get("/api/market/catalog")
    async def market_catalog(
        q: str = "",
        type: str = "",
        installed: Optional[str] = Query(default=None),
    ) -> List[Dict[str, Any]]:
        installed_bool: Optional[bool] = None
        if installed is not None:
            normalized = installed.strip().lower()
            if normalized in ("1", "true", "yes", "y"):
                installed_bool = True
            elif normalized in ("0", "false", "no", "n"):
                installed_bool = False
            elif normalized:
                raise HTTPException(
                    status_code=400,
                    detail="installed 参数仅支持 true/false/1/0",
                )

        return _market_app.list_market_catalog(
            q=q or None,
            extension_type=type or None,
            installed=installed_bool,
        )

    @app.post("/api/market/import-repo")
    async def market_import_repo(
        req: MarketImportRepoRequest,
    ) -> Dict[str, Any]:
        try:
            return _market_app.import_github_repo(
                repo_url=req.repo_url,
                kind=req.kind,
                auto_install=req.auto_install,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    # ── 移动端调试 API ────────────────────────────────────────
    from src.infrastructure.api.mobile_routes import create_mobile_router

    try:
        mobile_router = create_mobile_router()
        app.include_router(mobile_router)
        logger.info("移动端调试路由已挂载 (/api/mobile/*)")
    except Exception as e:
        logger.warning("移动端调试路由挂载失败: %s", e)

    # 只挂静态资源目录，避免吞掉 /ws/*
    if web_dist.is_dir():
        assets_dir = web_dist / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/", include_in_schema=False)
        async def index_page():
            index_file = web_dist / "index.html"
            if index_file.is_file():
                return FileResponse(str(index_file))
            raise HTTPException(status_code=404, detail="前端页面不存在")

    return app


app = create_app()
