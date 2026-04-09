"""
Mobile Debug API Routes — 前端通过 REST API 控制手机端 Agent。

支持的端点:
    GET  /api/mobile/config            获取配置
    POST /api/mobile/ping              探活
    POST /api/mobile/status            设备状态
    POST /api/mobile/screenshot        截图
    POST /api/mobile/task              发送任务
"""

from __future__ import annotations

import asyncio
import collections
import importlib.util
import inspect
import json
import logging
import os
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, Optional, cast

from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────
# Pydantic 请求/响应模型
# ──────────────────────────────────────────────────────────────


class MobileConfigRequest(BaseModel):
    """获取移动端配置。"""

    path: Optional[str] = Field(
        None, description="mobile_config.yaml 路径，默认使用环境变量"
    )


class MobileConfigResponse(BaseModel):
    """配置响应。"""

    transport: str
    target: str
    timeout: int
    command_timeout: int


class MobilePingRequest(BaseModel):
    """Ping 请求（可选参数，用于调整超时等）。"""

    timeout: Optional[float] = Field(None, description="等待响应超时（秒）")


class MobileTaskRequest(BaseModel):
    """任务请求。"""

    description: str = Field(..., description="任务描述/自然语言提示")
    timeout: Optional[float] = Field(None, description="任务超时（秒）")


class FeishuTaskRequest(BaseModel):
    """通过飞书发送任务。"""

    description: str = Field(..., description="任务描述/自然语言提示")
    timeout: Optional[float] = Field(None, description="任务超时（秒）")
    feishu_user_id: Optional[str] = Field(None, description="飞书目标用户ID（open_id）")


class FeishuTaskResponse(BaseModel):
    """飞书任务响应。"""

    success: bool
    command_id: str
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class MobileCommandResponse(BaseModel):
    """通用命令响应。"""

    success: bool
    command: str
    elapsed: float
    output: Optional[Any] = None
    error: Optional[str] = None
    data: Optional[Dict[str, Any]] = None


class CallbackEvent(BaseModel):
    """APK 兼容回调事件。"""

    event: str
    ts: float
    data: Dict[str, Any] = Field(default_factory=dict)


# ──────────────────────────────────────────────────────────────
# 全局移动端调试器实例
# ──────────────────────────────────────────────────────────────


_DEBUGGER: Optional[Any] = None
_EXECUTE_LOCK = asyncio.Lock()
_PING_CACHE_LOCK = asyncio.Lock()
_LAST_PING_OK_RESULT: Optional[Dict[str, Any]] = None
_LAST_PING_OK_AT: float = 0.0
_PING_CACHE_TTL: float = float(os.environ.get("MOBILE_PING_CACHE_TTL", "1.2"))

# 第三方平台 Relay
_FEISHU_RELAY: Optional[Any] = None
_FEISHU_RELAY_LOCK = asyncio.Lock()


def _ensure_mobile_packages(project_root: Path) -> None:
    """为 importlib 加载脚本建立最小包结构，支持相对导入。"""
    src_root = project_root / "src"

    domain_pkg = sys.modules.get("domain")
    if domain_pkg is None:
        domain_pkg = types.ModuleType("domain")
        domain_pkg.__path__ = [str(src_root / "domain")]
        sys.modules["domain"] = domain_pkg

    mobile_pkg = sys.modules.get("domain.mobile")
    if mobile_pkg is None:
        mobile_pkg = types.ModuleType("domain.mobile")
        mobile_pkg.__path__ = [str(src_root / "domain" / "mobile")]
        mobile_pkg.__package__ = "domain.mobile"
        sys.modules["domain.mobile"] = mobile_pkg


def _load_debug_mobile_module() -> Any:
    """按脚本路径加载 debug_mobile.py，避免 import 触发其它重量级模块。"""
    project_root = Path(__file__).parent.parent.parent.parent
    script_path = project_root / "scripts" / "debug_mobile.py"
    if not script_path.exists():
        raise HTTPException(status_code=500, detail=f"未找到脚本: {script_path}")

    _ensure_mobile_packages(project_root)

    module_name = "scripts.debug_mobile"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing

    spec = importlib.util.spec_from_file_location(
        module_name,
        str(script_path),
    )
    if spec is None or spec.loader is None:
        raise HTTPException(status_code=500, detail="加载 debug_mobile.py 失败")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _create_debugger() -> Any:
    """根据 mobile_config 的 transport 创建对应调试器。"""
    import yaml  # type: ignore[import-untyped]

    cfg_path = _resolve_mobile_config_path()
    if not os.path.exists(cfg_path):
        raise HTTPException(status_code=404, detail=f"配置文件不存在: {cfg_path}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    transport = cfg.get("transport", "")
    module = _load_debug_mobile_module()

    if transport == "http_relay":
        return module.HttpDebugger(cfg_path)

    raise HTTPException(
        status_code=400,
        detail=(f"当前 transport={transport!r} 已退役；" "前端调试仅支持 http_relay"),
    )


def _get_debugger() -> Any:
    """获取或创建全局移动端调试器实例。"""
    global _DEBUGGER
    if _DEBUGGER is not None:
        return _DEBUGGER

    try:
        _DEBUGGER = _create_debugger()
        logger.info("MobileDebugger 已初始化")
        return _DEBUGGER
    except HTTPException:
        raise
    except Exception as e:
        logger.error("初始化 MobileDebugger 失败: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"移动端调试器初始化失败: {e}")


def _resolve_mobile_config_path() -> str:
    """解析 mobile_config.yaml 路径。"""
    cfg_path = os.environ.get("MOBILE_CONFIG")
    if cfg_path:
        if not os.path.isabs(cfg_path):
            from src import get_project_root

            cfg_path = str(get_project_root() / cfg_path)
        return cfg_path
    # 默认路径
    from src import get_project_root

    return str(get_project_root() / "configs" / "mobile_config.yaml")


def _load_mobile_transport() -> str:
    """读取当前 mobile transport，异常时返回空字符串。"""
    try:
        import yaml

        cfg_path = _resolve_mobile_config_path()
        if not os.path.exists(cfg_path):
            return ""
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        if isinstance(cfg, dict):
            return str(cfg.get("transport", "") or "")
    except Exception:
        return ""
    return ""


async def _get_feishu_relay() -> Optional[Any]:
    """获取或初始化全局飞书 Relay 实例。

    Returns:
        FeishuRelay 实例或 None（未配置）
    """
    global _FEISHU_RELAY

    if _FEISHU_RELAY is not None:
        return _FEISHU_RELAY

    try:
        import yaml

        cfg_path = _resolve_mobile_config_path()
        if not os.path.exists(cfg_path):
            logger.warning("飞书Relay: 配置文件不存在")
            return None

        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

        third_party = cfg.get("third_party_platforms", {})
        feishu_cfg = third_party.get("feishu", {})

        if not feishu_cfg.get("enabled", False):
            logger.info("飞书Relay: 未在配置中启用")
            return None

        app_id = feishu_cfg.get("app_id", "")
        app_secret = feishu_cfg.get("app_secret", "")
        target_user_id = feishu_cfg.get("target_user_id", "")

        if not (app_id and app_secret and target_user_id):
            logger.error(
                "飞书Relay: 配置不完整 (app_id=%s, app_secret=%s, target_user_id=%s)",
                bool(app_id),
                bool(app_secret),
                bool(target_user_id),
            )
            return None

        # 动态导入 feishu_relay
        from src.domain.mobile.relay import FeishuRelay

        _FEISHU_RELAY = FeishuRelay(
            app_id=app_id,
            app_secret=app_secret,
            target_user_id=target_user_id,
            timeout=feishu_cfg.get("timeout", 300),
            poll_interval=feishu_cfg.get("poll_interval", 0.5),
        )

        logger.info(
            "飞书Relay 初始化成功: target_user=%s",
            target_user_id[:20],
        )
        return _FEISHU_RELAY

    except Exception as e:
        logger.error("飞书Relay 初始化失败: %s", e, exc_info=True)
        return None


async def _execute_via_platform_bridge(
    command: str,
    task_desc: str = "",
) -> Optional[Dict[str, Any]]:
    """第三方平台已下线，移动命令统一走 internal relay / debugger。"""
    return None


async def _execute_command(
    command: str,
    task_desc: str = "",
    timeout: Optional[float] = None,
) -> Dict[str, Any]:
    """执行移动端命令并规范化响应。"""
    async with _EXECUTE_LOCK:
        try:
            platform_result = await _execute_via_platform_bridge(
                command,
                task_desc,
            )
            if platform_result is not None:
                return platform_result

            debugger = _get_debugger()
            started_at = time.time()
            if timeout is None:
                result = await debugger._run_command(command, task_desc)
            else:
                try:
                    result = await debugger._run_command(
                        command,
                        task_desc,
                        timeout_override=timeout,
                    )
                except TypeError:
                    # 兼容旧调试器签名（无 timeout_override 参数）
                    result = await debugger._run_command(command, task_desc)
            elapsed = time.time() - started_at
            return MobileCommandResponse(
                success=result.get("success", True),
                command=command,
                elapsed=elapsed,
                output=result.get("output") or result.get("result"),
                error=result.get("error"),
                data=result,
            ).model_dump()
        except HTTPException:
            raise
        except Exception as e:
            logger.error("%s 失败: %s", command, e)
            raise HTTPException(status_code=500, detail=str(e))


async def _get_protocol_bridge() -> Any:
    """获取当前移动协议桥。"""
    debugger = _get_debugger()
    ensure_runtime = getattr(debugger, "_ensure_runtime", None)
    if callable(ensure_runtime):
        maybe_awaitable = ensure_runtime()
        if inspect.isawaitable(maybe_awaitable):
            await maybe_awaitable

    return getattr(debugger, "_bridge", None)


async def _route_protocol_callback(evt: CallbackEvent) -> bool:
    """将 APK 通过 callback 回推的协议消息重新喂回移动桥。"""
    if evt.event not in {"protocol_message", "protocol_rsp"}:
        return False

    text = evt.data.get("text")
    if not isinstance(text, str) or not text.strip():
        logger.warning("APK protocol callback 缺少 text 字段: %s", evt.data)
        return False

    try:
        bridge = await _get_protocol_bridge()
    except Exception as e:
        logger.warning("获取协议桥失败，跳过 protocol callback reinject: %s", e)
        return False

    if bridge is None:
        logger.warning("未找到协议桥，跳过 protocol callback reinject")
        return False

    on_message = getattr(bridge, "on_protocol_message", None)
    bridge_method_name = "on_protocol_message"

    if not callable(on_message):
        logger.warning("协议桥不支持协议回注入口，跳过 reinject")
        return False

    try:
        maybe_awaitable = on_message(text)
        if inspect.isawaitable(maybe_awaitable):
            await maybe_awaitable
        logger.info("protocol callback reinject via %s", bridge_method_name)
        return True
    except Exception as e:
        logger.warning("protocol callback reinject 失败: %s", e, exc_info=True)
        return False


# ──────────────────────────────────────────────────────────────
# API 路由
# ──────────────────────────────────────────────────────────────


def create_mobile_router() -> APIRouter:
    """创建移动端调试路由。"""
    router = APIRouter(prefix="/api/mobile", tags=["mobile"])

    @router.get("/config", response_model=MobileConfigResponse)
    async def get_mobile_config() -> Dict[str, Any]:
        """获取移动端配置。"""
        try:
            cfg_path = _resolve_mobile_config_path()
            if not os.path.exists(cfg_path):
                raise HTTPException(
                    status_code=404, detail=f"配置文件不存在: {cfg_path}"
                )

            import yaml

            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}

            transport = cfg.get("transport", "unknown")
            timeout = 120
            command_timeout = 30

            if transport != "http_relay":
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"当前 transport={transport!r} 已退役；"
                        "移动调试接口仅支持 http_relay"
                    ),
                )

            relay_cfg = cfg.get("http_relay", {})
            port = relay_cfg.get("apk_http_port", 19876)
            target = f"127.0.0.1:{port}"
            timeout = relay_cfg.get("task_timeout", 600)
            command_timeout = relay_cfg.get("command_timeout", 30)

            return {
                "transport": transport,
                "target": target,
                "timeout": timeout,
                "command_timeout": command_timeout,
            }
        except HTTPException:
            raise
        except Exception as e:
            logger.error("获取配置失败: %s", e)
            raise HTTPException(status_code=500, detail=str(e))

    @router.post("/ping", response_model=MobileCommandResponse)
    async def mobile_ping(
        req: Optional[MobilePingRequest] = None,
    ) -> Dict[str, Any]:
        """探活 APK。"""
        global _LAST_PING_OK_RESULT, _LAST_PING_OK_AT

        async with _PING_CACHE_LOCK:
            now = time.time()
            if (
                _LAST_PING_OK_RESULT is not None
                and now - _LAST_PING_OK_AT <= _PING_CACHE_TTL
            ):
                cached = dict(_LAST_PING_OK_RESULT)
                data = cached.get("data")
                if isinstance(data, dict):
                    cached["data"] = {**data, "cache_hit": True}
                return cached

            timeout = req.timeout if req is not None else None
            result = await _execute_command("ping", "", timeout=timeout)
            if result.get("success") is True:
                _LAST_PING_OK_RESULT = dict(result)
                _LAST_PING_OK_AT = time.time()
            return result

    @router.post("/status", response_model=MobileCommandResponse)
    async def mobile_status() -> Dict[str, Any]:
        """查询设备状态。"""
        return await _execute_command("status", "")

    @router.post("/screenshot", response_model=MobileCommandResponse)
    async def mobile_screenshot() -> Dict[str, Any]:
        """截图。"""
        return await _execute_command("screenshot", "")

    @router.post("/task", response_model=MobileCommandResponse)
    async def mobile_task(req: MobileTaskRequest) -> Dict[str, Any]:
        """发送任务。"""
        return await _execute_command(
            "task",
            req.description,
            timeout=req.timeout,
        )

    @router.post("/via-feishu", response_model=FeishuTaskResponse)
    async def mobile_task_via_feishu(req: FeishuTaskRequest) -> Dict[str, Any]:
        """通过飞书向手机发送任务并等待结果。

        流程：
            1. 获取飞书Relay实例
            2. 构造mobile_cmd并通过飞书API发送
            3. 等待手机端回复
            4. 返回结果
        """
        from src.domain.mobile.protocol import MobileCommand, generate_cmd_id

        started_at = time.time()

        try:
            relay = await _get_feishu_relay()
            if relay is None:
                return {
                    "success": False,
                    "command_id": "",
                    "error": "飞书Relay未配置或初始化失败",
                }

            # 检查连接
            if not await relay.check_connection():
                return {
                    "success": False,
                    "command_id": "",
                    "error": "飞书连接失败",
                }

            # 生成命令
            cmd_id = generate_cmd_id()
            cmd = MobileCommand(
                cmd="task",
                params={"description": req.description},
                cmd_id=cmd_id,
            )

            # 准备命令数据（序列化为dict）
            cmd_data = {
                "cmd": cmd.cmd,
                "params": cmd.params,
                "id": cmd.cmd_id,
                "ts": cmd.ts,
            }

            # 发送命令
            target_user = req.feishu_user_id  # 可选的用户覆盖
            if not await relay.send_command(
                cmd_id=cmd_id,
                cmd_data=cmd_data,
                target_id=target_user,
            ):
                return {
                    "success": False,
                    "command_id": cmd_id,
                    "error": "命令发送失败",
                }

            # 等待响应
            timeout = req.timeout or 300
            response = await relay.wait_response(cmd_id, timeout=timeout)

            elapsed = time.time() - started_at

            if response is None:
                return {
                    "success": False,
                    "command_id": cmd_id,
                    "error": f"等待响应超时 ({timeout}s)",
                }

            # 返回结果
            ok = response.get("ok", False)
            return {
                "success": ok,
                "command_id": cmd_id,
                "result": response.get("data") if ok else None,
                "error": response.get("error") if not ok else None,
            }

        except Exception as e:
            logger.exception("通过飞书发送任务异常")
            return {
                "success": False,
                "command_id": "",
                "error": f"异常: {str(e)[:200]}",
            }

    # ── 方案 A: APK 主动回调 ──────────────────────────────────

    # 内存事件缓冲（最多 200 条，FIFO 淘汰）
    _callback_buffer: collections.deque = collections.deque(maxlen=200)

    @router.post("/callback")
    async def mobile_callback(
        evt: CallbackEvent = Body(...),
    ) -> Dict[str, Any]:
        """接收 APK 主动推送的事件（方案 A，通过 adb reverse 映射）。

        APK 可通过兼容旁路向 /api/mobile/callback POST 事件。
        事件写入内存缓冲，可通过 GET /api/mobile/events 读取。
        """
        routed = await _route_protocol_callback(evt)
        record = evt.model_dump()
        if routed:
            record["routed"] = True
        _callback_buffer.append(record)
        logger.info(
            "APK callback: event=%s, routed=%s, data=%s",
            evt.event,
            routed,
            str(evt.data)[:120],
        )
        return {"ok": True, "routed": routed}

    @router.get("/events")
    async def mobile_events(
        limit: int = 50,
        clear: bool = False,
    ) -> Dict[str, Any]:
        """读取 APK 推送的事件列表（最新在前）。

        ?limit=N   返回最近 N 条（默认 50）
        ?clear=1   读取后清空缓冲
        """
        debugger_items: list[Dict[str, Any]] = []
        debugger = _get_debugger()
        ensure_runtime = getattr(debugger, "_ensure_runtime", None)
        if callable(ensure_runtime):
            maybe_awaitable = ensure_runtime()
            if inspect.isawaitable(maybe_awaitable):
                await maybe_awaitable

        getter = getattr(debugger, "get_buffered_events", None)
        if callable(getter):
            items = getter(limit=limit, clear=clear)
            if items is not None:
                debugger_items = list(cast(list[Dict[str, Any]], items))

        callback_items = list(_callback_buffer)[-limit:][::-1]
        if clear:
            _callback_buffer.clear()

        merged = debugger_items + [
            item for item in callback_items if item not in debugger_items
        ]
        items = merged[:limit]
        return {"count": len(items), "events": items}

    # ── 方案 B: 后端轮询 APK /messages ───────────────────────

    @router.get("/messages")
    async def mobile_messages(port: int = 19876) -> Dict[str, Any]:
        """从 APK 的本地 HTTP 服务器拉取并返回消息队列（方案 B 轮询）。

        APK 的 GET /messages 返回通知队列并自动清空。
        需要 adb forward tcp:<port> tcp:<port> 已执行（update_phone_apk.sh 会自动完成）。
        """
        import httpx

        apk_url = f"http://127.0.0.1:{port}/messages"
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                resp = await client.get(apk_url)
                resp.raise_for_status()
                messages = resp.json()
        except httpx.ConnectError:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"无法连接 APK HTTP 服务器 ({apk_url})。"
                    "请确认 adb forward 已执行且 APK 在运行。"
                ),
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"拉取消息失败: {e}")

        return {"count": len(messages), "messages": messages}

    # ── 方案 C: SSE 日志流 ──────────────────────────────────────

    @router.get("/logs/stream")
    async def mobile_logs_stream(
        port: int = 19876,
        interval: float = 1.0,
    ) -> StreamingResponse:
        """SSE 日志流—实时把 APK 日志行推流到前端面板。

        前端使用 EventSource('/api/mobile/logs/stream') 连接。
        每个 SSE 事件 data 字段为单条日志行的 JSON: {"line": "...", "ts": ...}.

        参数:
            port     APK HTTP 服务端口（需已执行 adb forward）
            interval 轮询间隔秒数（默认 1.0）
        """
        import httpx

        apk_base = f"http://127.0.0.1:{port}"

        async def _event_generator():
            cursor = 0
            # 首先发送一个连接确认心跳
            yield 'event: connected\ndata: {"ok": true}\n\n'
            async with httpx.AsyncClient(timeout=5.0) as client:
                while True:
                    try:
                        resp = await client.get(
                            f"{apk_base}/logs",
                            params={"since": cursor},
                        )
                        resp.raise_for_status()
                        payload = resp.json()
                        lines: list = payload.get("lines", [])
                        new_total: int = payload.get("total", cursor)
                        for line in lines:
                            data = json.dumps(
                                {"line": line, "ts": time.time()}, ensure_ascii=False
                            )
                            yield f"data: {data}\n\n"
                        cursor = new_total
                    except httpx.ConnectError:
                        err = json.dumps({"error": "APK 断线，请检查 adb forward"})
                        yield f"event: error\ndata: {err}\n\n"
                    except asyncio.CancelledError:
                        break
                    except Exception as e:
                        err = json.dumps({"error": str(e)})
                        yield f"event: error\ndata: {err}\n\n"
                    try:
                        await asyncio.sleep(interval)
                    except asyncio.CancelledError:
                        break

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return router
