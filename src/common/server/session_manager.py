"""
WebSocket 会话管理器 — 管理 WebSocket 连接的多轮对话生命周期。

每个 WebSocket 连接对应一个独立的 ChatSession, 内部持有
HostCodeActSession + EventStream 监听器, 实现实时事件推送。

消息协议 (JSON over WebSocket):

Client → Server:
  {"type": "chat", "content": "帮我写个 hello world"}
  {"type": "ping"}

Server → Client:
  {"type": "connected", "session_id": "..."}
  {"type": "event", "event": {...}}
  {"type": "result", "data": {"output": ..., "iterations": ..., ...}}
  {"type": "error", "message": "..."}
  {"type": "status", "status": "thinking" | "idle"}
  {"type": "pong"}
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class ChatSession:
    """一个 WebSocket 连接对应的聊天会话。

    封装 HostCodeActSession 的同步 chat() 调用,
    通过 EventStream 监听器将事件实时推送到 asyncio Queue。
    """

    def __init__(
        self,
        session_id: str,
        llm_strategy: str = "cloud_only",
        timeout: int = 60,
        max_iterations: Optional[int] = None,
        condenser_max_tokens: Optional[int] = None,
        condenser_keep_recent: Optional[int] = None,
        extra_tools: Optional[list] = None,
    ):
        self.session_id = session_id
        self._llm_strategy = llm_strategy
        self._timeout = timeout
        self._max_iterations = max_iterations
        self._condenser_max_tokens = condenser_max_tokens
        self._condenser_keep_recent = condenser_keep_recent
        self._extra_tools = extra_tools
        self._host_session: Any = None
        self._event_queue: asyncio.Queue = asyncio.Queue()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._closed = False
        self._store: Any = None  # SessionStore (延迟导入)

    def _get_store(self):
        if self._store is None:
            from server.persistence import get_session_store

            self._store = get_session_store()
        return self._store

    def _ensure_session(self) -> None:
        """延迟创建 HostCodeActSession (首次 chat 时)。"""
        if self._host_session is not None:
            return

        from src.application.orchestration.orchestrator import HostCodeActSession

        self._host_session = HostCodeActSession(
            llm_strategy=self._llm_strategy,
            timeout=self._timeout,
            max_iterations=self._max_iterations,
            condenser_max_tokens=self._condenser_max_tokens,
            condenser_keep_recent=self._condenser_keep_recent,
            extra_tools=self._extra_tools,
        )
        # 注册事件监听器
        self._host_session._agent.event_stream.add_listener(self._on_event)

    def _on_event(self, record: Dict[str, Any]) -> None:
        """EventStream 监听回调 — 在同步线程中被调用。"""
        if self._closed:
            return
        if self._loop is not None:
            # 跨线程安全地将事件放入 asyncio Queue
            self._loop.call_soon_threadsafe(self._event_queue.put_nowait, record)

    async def chat(self, message: str) -> Dict[str, Any]:
        """发送消息并异步返回结果, 期间事件通过 event_queue 实时推送。"""
        self._loop = asyncio.get_event_loop()
        self._ensure_session()

        # 持久化用户消息
        try:
            store = self._get_store()
            store.add_message(self.session_id, "user", message)
        except Exception as e:
            logger.warning("持久化用户消息失败: %s", e)

        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, self._host_session.chat, message)

        # 持久化 Agent 回复和事件快照
        try:
            store = self._get_store()
            output = result.get("output", "")
            if output:
                store.add_message(self.session_id, "assistant", output)
            # 保存 EventStream 快照
            if self._host_session:
                events_json = self._host_session._agent.event_stream.to_json()
                store.save_events(self.session_id, events_json)
        except Exception as e:
            logger.warning("持久化结果失败: %s", e)

        return result

    async def get_event(self, timeout: float = 0.1) -> Optional[Dict[str, Any]]:
        """非阻塞地从事件队列获取一个事件。"""
        try:
            return await asyncio.wait_for(self._event_queue.get(), timeout=timeout)
        except asyncio.TimeoutError:
            return None

    def drain_events(self) -> list:
        """一次性取出队列中所有待发送事件。"""
        events = []
        while not self._event_queue.empty():
            try:
                events.append(self._event_queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        return events

    @property
    def turn_count(self) -> int:
        if self._host_session:
            return self._host_session.turn_count
        return 0

    @property
    def agent(self):
        """返回底层 CodeActAgent 实例 (用于确认机制)。"""
        if self._host_session:
            return self._host_session._agent
        return None

    @property
    def event_count(self) -> int:
        if self._host_session:
            return self._host_session.event_count
        return 0

    def close(self) -> None:
        """关闭会话并清理资源。"""
        self._closed = True
        if self._host_session:
            # 提取会话记忆
            try:
                from src.infrastructure.memory.store import get_memory_store

                store = self._get_store()
                messages = store.get_messages(self.session_id)
                if messages:
                    # 将 assistant 消息拼接为摘要, 供记忆提取
                    summary_parts = [
                        m["content"]
                        for m in messages
                        if m["role"] == "assistant" and m["content"]
                    ]
                    if summary_parts:
                        summary = "\n".join(summary_parts[-5:])  # 取最近 5 条
                        mem_store = get_memory_store()
                        mem_store.extract_from_summary(summary, self.session_id)
            except Exception as e:
                logger.debug("记忆提取失败 (非致命): %s", e)

            # 移除监听器
            try:
                self._host_session._agent.event_stream.remove_listener(self._on_event)
            except Exception:
                pass
            self._host_session.close()
            self._host_session = None
        logger.info("ChatSession 已关闭: %s", self.session_id)


class SessionManager:
    """管理所有活跃的 WebSocket 聊天会话。"""

    def __init__(self, disconnect_grace_period: float = 30.0) -> None:
        self._sessions: Dict[str, ChatSession] = {}
        self._cleanup_handles: Dict[str, asyncio.Handle] = {}
        self._disconnect_grace_period = max(0.0, disconnect_grace_period)

    def _cancel_cleanup(self, session_id: str) -> bool:
        handle = self._cleanup_handles.pop(session_id, None)
        if handle is None:
            return False
        handle.cancel()
        return True

    def create_session(
        self,
        session_id: Optional[str] = None,
        llm_strategy: str = "cloud_only",
        timeout: int = 60,
        max_iterations: Optional[int] = None,
        condenser_max_tokens: Optional[int] = None,
        condenser_keep_recent: Optional[int] = None,
        extra_tools: Optional[list] = None,
    ) -> ChatSession:
        session_id = session_id or f"ws-{uuid.uuid4().hex[:12]}"
        self._cancel_cleanup(session_id)
        session = ChatSession(
            session_id=session_id,
            llm_strategy=llm_strategy,
            timeout=timeout,
            max_iterations=max_iterations,
            condenser_max_tokens=condenser_max_tokens,
            condenser_keep_recent=condenser_keep_recent,
            extra_tools=extra_tools,
        )
        self._sessions[session_id] = session

        # 持久化会话
        try:
            from server.persistence import get_session_store

            store = get_session_store()
            store.create_session(
                session_id,
                config={"llm_strategy": llm_strategy, "timeout": timeout},
            )
        except Exception as e:
            logger.warning("持久化会话失败: %s", e)

        logger.info("会话已创建: %s", session_id)
        return session

    def get_session(self, session_id: str) -> Optional[ChatSession]:
        return self._sessions.get(session_id)

    def resume_session(self, session_id: str) -> Optional[ChatSession]:
        session = self._sessions.get(session_id)
        if session is None:
            return None
        self._cancel_cleanup(session_id)
        logger.info("会话已恢复: %s", session_id)
        return session

    def schedule_session_cleanup(self, session_id: str) -> None:
        session = self._sessions.get(session_id)
        if session is None:
            return
        if self._cancel_cleanup(session_id):
            logger.debug("会话延迟清理已刷新: %s", session_id)

        if self._disconnect_grace_period == 0:
            self.remove_session(session_id)
            return

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self.remove_session(session_id)
            return

        def _cleanup() -> None:
            self._cleanup_handles.pop(session_id, None)
            self.remove_session(session_id)

        self._cleanup_handles[session_id] = loop.call_later(
            self._disconnect_grace_period,
            _cleanup,
        )
        logger.info(
            "会话进入断线保活: %s (%.1f 秒后清理)",
            session_id,
            self._disconnect_grace_period,
        )

    def remove_session(self, session_id: str) -> None:
        self._cancel_cleanup(session_id)
        session = self._sessions.pop(session_id, None)
        if session:
            session.close()

    @property
    def active_count(self) -> int:
        return len(self._sessions)

    def shutdown(self) -> None:
        """关闭所有会话。"""
        for sid in list(self._sessions):
            self.remove_session(sid)
        logger.info("SessionManager 已关闭")
