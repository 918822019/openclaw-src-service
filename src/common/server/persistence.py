"""
SQLite 会话持久化 — 存储对话历史、事件流到本地数据库。

支持:
  - 会话元信息 (session_id, 创建时间, 状态)
  - 消息历史 (role + content)
  - 事件快照 (EventStream 的完整 JSON)
  - 断线恢复: 根据 session_id 重建 EventStream
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_DEFAULT_DB_PATH = (
    Path(__file__).resolve().parent.parent.parent / "data" / "openclaw.db"
)


class SessionStore:
    """SQLite 会话持久化存储。线程安全。"""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self._db_path = db_path or _DEFAULT_DB_PATH
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._init_schema()

    def _get_conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = sqlite3.connect(
                str(self._db_path), check_same_thread=False
            )
            self._local.conn.row_factory = sqlite3.Row
            self._local.conn.execute("PRAGMA journal_mode=WAL")
        return self._local.conn

    def _init_schema(self) -> None:
        conn = self._get_conn()
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                status TEXT DEFAULT 'active',
                title TEXT DEFAULT '',
                config TEXT DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                timestamp REAL NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id)
            );

            CREATE TABLE IF NOT EXISTS event_snapshots (
                session_id TEXT PRIMARY KEY,
                events_json TEXT NOT NULL,
                updated_at REAL NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id)
            );

            CREATE INDEX IF NOT EXISTS idx_messages_session
                ON messages(session_id, timestamp);
            """
        )
        conn.commit()
        logger.info("SQLite 已初始化: %s", self._db_path)

    # ─── 会话 CRUD ────────────────────────────────────────

    def create_session(
        self,
        session_id: str,
        config: Optional[Dict[str, Any]] = None,
        title: str = "",
    ) -> None:
        now = time.time()
        conn = self._get_conn()
        conn.execute(
            "INSERT OR REPLACE INTO sessions (session_id, created_at, updated_at, title, config) VALUES (?, ?, ?, ?, ?)",
            (session_id, now, now, title, json.dumps(config or {})),
        )
        conn.commit()

    def update_session(self, session_id: str, **kwargs: Any) -> None:
        sets = ["updated_at = ?"]
        vals: list = [time.time()]
        for key in ("status", "title"):
            if key in kwargs:
                sets.append(f"{key} = ?")
                vals.append(kwargs[key])
        vals.append(session_id)
        conn = self._get_conn()
        conn.execute(
            f"UPDATE sessions SET {', '.join(sets)} WHERE session_id = ?", vals
        )
        conn.commit()

    def list_sessions(self, limit: int = 50) -> List[Dict[str, Any]]:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT session_id, created_at, updated_at, status, title FROM sessions ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        return dict(row) if row else None

    def delete_session(self, session_id: str) -> None:
        conn = self._get_conn()
        conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM event_snapshots WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
        conn.commit()

    # ─── 消息 ────────────────────────────────────────────

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        timestamp: Optional[float] = None,
    ) -> None:
        conn = self._get_conn()
        conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
            (session_id, role, content, timestamp or time.time()),
        )
        conn.execute(
            "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
            (time.time(), session_id),
        )
        conn.commit()

    def get_messages(self, session_id: str) -> List[Dict[str, Any]]:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT role, content, timestamp FROM messages WHERE session_id = ? ORDER BY timestamp",
            (session_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    # ─── EventStream 快照 ────────────────────────────────

    def save_events(self, session_id: str, events_json: str) -> None:
        conn = self._get_conn()
        conn.execute(
            "INSERT OR REPLACE INTO event_snapshots (session_id, events_json, updated_at) VALUES (?, ?, ?)",
            (session_id, events_json, time.time()),
        )
        conn.commit()

    def load_events(self, session_id: str) -> Optional[str]:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT events_json FROM event_snapshots WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return row["events_json"] if row else None

    def close(self) -> None:
        if hasattr(self._local, "conn") and self._local.conn:
            self._local.conn.close()
            self._local.conn = None

    # ─── 会话 Fork ───────────────────────────────────────

    def fork_session(
        self,
        source_session_id: str,
        new_session_id: str,
        up_to_message: Optional[int] = None,
        title: Optional[str] = None,
    ) -> bool:
        """从已有会话创建分支。

        复制 source_session_id 的消息 (截止到 up_to_message 条) 到新会话。

        Args:
            source_session_id: 源会话 ID
            new_session_id: 新会话 ID
            up_to_message: 复制到第 N 条消息 (None = 全部)
            title: 新会话标题 (默认在原标题后加 " (fork)")

        Returns:
            True 成功, False 源会话不存在
        """
        source = self.get_session(source_session_id)
        if not source:
            return False

        # 获取要复制的消息
        messages = self.get_messages(source_session_id)
        if up_to_message is not None and up_to_message > 0:
            messages = messages[:up_to_message]

        # 创建新会话
        fork_title = title or f"{source.get('title', '')} (fork)".strip()
        config_str = source.get("config", "{}")
        config = json.loads(config_str) if isinstance(config_str, str) else config_str
        self.create_session(new_session_id, config=config, title=fork_title)

        # 复制消息
        conn = self._get_conn()
        for msg in messages:
            conn.execute(
                "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
                (new_session_id, msg["role"], msg["content"], msg["timestamp"]),
            )
        conn.commit()

        # 复制事件快照 (如有)
        events_json = self.load_events(source_session_id)
        if events_json:
            self.save_events(new_session_id, events_json)

        logger.info(
            "会话已 fork: %s → %s (%d 条消息)",
            source_session_id,
            new_session_id,
            len(messages),
        )
        return True


# 全局单例
_global_store: Optional[SessionStore] = None
_store_lock = threading.Lock()


def get_session_store() -> SessionStore:
    global _global_store
    if _global_store is None:
        with _store_lock:
            if _global_store is None:
                _global_store = SessionStore()
    return _global_store
