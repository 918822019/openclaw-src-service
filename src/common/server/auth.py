"""
API 认证与用户管理 — 为 OpenClaw-W Server 提供安全的访问控制。

支持:
  - API Key 认证 (Bearer token)
  - 用户创建/管理
  - 简单的速率限制 (基于令牌桶)
  - 用户级别的 Token 消耗追踪
  - SQLite 持久化
"""

from __future__ import annotations

import hashlib
import logging
import os
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_DEFAULT_DB_PATH = (
    Path(__file__).resolve().parent.parent.parent / "data" / "openclaw.db"
)

# 环境变量控制是否启用认证
AUTH_ENABLED = os.environ.get("OPENCLAW_AUTH_ENABLED", "false").lower() in (
    "true",
    "1",
    "yes",
)
ADMIN_API_KEY = os.environ.get("OPENCLAW_ADMIN_API_KEY", "")


def _hash_key(api_key: str) -> str:
    """对 API Key 做 SHA-256 哈希存储 (不明文保存)。"""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


@dataclass
class User:
    """用户数据。"""

    user_id: str
    name: str = ""
    role: str = "user"  # "admin" | "user"
    api_key_hash: str = ""
    created_at: float = 0.0
    last_active: float = 0.0
    total_tokens: int = 0
    request_count: int = 0
    rate_limit: int = 60  # 每分钟最大请求数
    is_active: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "user_id": self.user_id,
            "name": self.name,
            "role": self.role,
            "created_at": self.created_at,
            "last_active": self.last_active,
            "total_tokens": self.total_tokens,
            "request_count": self.request_count,
            "rate_limit": self.rate_limit,
            "is_active": self.is_active,
        }


class RateLimiter:
    """简单的令牌桶速率限制器。"""

    def __init__(self) -> None:
        self._buckets: Dict[str, dict] = {}
        self._lock = threading.Lock()

    def check(self, user_id: str, max_per_minute: int = 60) -> bool:
        """检查用户是否在速率限制内。返回 True 表示允许。"""
        now = time.time()
        with self._lock:
            if user_id not in self._buckets:
                self._buckets[user_id] = {"tokens": max_per_minute, "last_refill": now}

            bucket = self._buckets[user_id]
            # 补充令牌
            elapsed = now - bucket["last_refill"]
            refill = elapsed * (max_per_minute / 60.0)
            bucket["tokens"] = min(max_per_minute, bucket["tokens"] + refill)
            bucket["last_refill"] = now

            if bucket["tokens"] >= 1:
                bucket["tokens"] -= 1
                return True
            return False


class AuthStore:
    """用户与 API Key 存储 (SQLite)。"""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self._db_path = db_path or _DEFAULT_DB_PATH
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._rate_limiter = RateLimiter()
        self._init_schema()
        self._ensure_admin()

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
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                name TEXT NOT NULL DEFAULT '',
                role TEXT NOT NULL DEFAULT 'user',
                api_key_hash TEXT NOT NULL UNIQUE,
                created_at REAL NOT NULL,
                last_active REAL NOT NULL,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                request_count INTEGER NOT NULL DEFAULT 0,
                rate_limit INTEGER NOT NULL DEFAULT 60,
                is_active INTEGER NOT NULL DEFAULT 1
            );
            CREATE INDEX IF NOT EXISTS idx_users_api_key
                ON users(api_key_hash);
        """
        )
        conn.commit()

    def _ensure_admin(self) -> None:
        """确保存在至少一个 admin 用户 (首次启动时自动创建)。"""
        conn = self._get_conn()
        row = conn.execute(
            "SELECT COUNT(*) as c FROM users WHERE role = 'admin'"
        ).fetchone()
        if row["c"] == 0:
            if ADMIN_API_KEY:
                self.create_user("admin", "Admin", role="admin", api_key=ADMIN_API_KEY)
                logger.info("已使用环境变量创建 admin 用户")
            else:
                key = self.create_user("admin", "Admin", role="admin")
                logger.info("已自动创建 admin 用户, API Key: %s", key)

    def create_user(
        self,
        user_id: str,
        name: str = "",
        role: str = "user",
        rate_limit: int = 60,
        api_key: Optional[str] = None,
    ) -> str:
        """创建用户并返回 API Key (明文, 仅返回一次)。"""
        if api_key is None:
            api_key = f"ocw-{secrets.token_hex(24)}"
        key_hash = _hash_key(api_key)
        now = time.time()
        conn = self._get_conn()
        try:
            conn.execute(
                "INSERT INTO users (user_id, name, role, api_key_hash, created_at, last_active, rate_limit) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (user_id, name, role, key_hash, now, now, rate_limit),
            )
            conn.commit()
        except sqlite3.IntegrityError:
            # 用户已存在, 更新 key
            conn.execute(
                "UPDATE users SET api_key_hash = ?, name = ?, role = ? WHERE user_id = ?",
                (key_hash, name, role, user_id),
            )
            conn.commit()
        return api_key

    def authenticate(self, api_key: str) -> Optional[User]:
        """验证 API Key, 返回用户或 None。"""
        key_hash = _hash_key(api_key)
        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM users WHERE api_key_hash = ? AND is_active = 1",
            (key_hash,),
        ).fetchone()
        if not row:
            return None
        user = self._row_to_user(row)
        # 更新活跃时间和请求计数
        conn.execute(
            "UPDATE users SET last_active = ?, request_count = request_count + 1 WHERE user_id = ?",
            (time.time(), user.user_id),
        )
        conn.commit()
        return user

    def check_rate_limit(self, user: User) -> bool:
        """检查速率限制。"""
        return self._rate_limiter.check(user.user_id, user.rate_limit)

    def track_tokens(self, user_id: str, tokens: int) -> None:
        """记录用户的 Token 消耗。"""
        conn = self._get_conn()
        conn.execute(
            "UPDATE users SET total_tokens = total_tokens + ? WHERE user_id = ?",
            (tokens, user_id),
        )
        conn.commit()

    def list_users(self) -> List[User]:
        conn = self._get_conn()
        rows = conn.execute("SELECT * FROM users ORDER BY created_at DESC").fetchall()
        return [self._row_to_user(r) for r in rows]

    def get_user(self, user_id: str) -> Optional[User]:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM users WHERE user_id = ?", (user_id,)
        ).fetchone()
        return self._row_to_user(row) if row else None

    def deactivate_user(self, user_id: str) -> bool:
        conn = self._get_conn()
        cursor = conn.execute(
            "UPDATE users SET is_active = 0 WHERE user_id = ?", (user_id,)
        )
        conn.commit()
        return cursor.rowcount > 0

    def regenerate_key(self, user_id: str) -> Optional[str]:
        """重新生成用户的 API Key。"""
        new_key = f"ocw-{secrets.token_hex(24)}"
        key_hash = _hash_key(new_key)
        conn = self._get_conn()
        cursor = conn.execute(
            "UPDATE users SET api_key_hash = ? WHERE user_id = ?",
            (key_hash, user_id),
        )
        conn.commit()
        return new_key if cursor.rowcount > 0 else None

    def _row_to_user(self, row: sqlite3.Row) -> User:
        return User(
            user_id=row["user_id"],
            name=row["name"],
            role=row["role"],
            api_key_hash=row["api_key_hash"],
            created_at=row["created_at"],
            last_active=row["last_active"],
            total_tokens=row["total_tokens"],
            request_count=row["request_count"],
            rate_limit=row["rate_limit"],
            is_active=bool(row["is_active"]),
        )


# ─── 全局单例 ────────────────────────────────────────────

_global_auth: Optional[AuthStore] = None
_auth_lock = threading.Lock()


def get_auth_store() -> AuthStore:
    global _global_auth
    if _global_auth is None:
        with _auth_lock:
            if _global_auth is None:
                _global_auth = AuthStore()
    return _global_auth


def is_auth_enabled() -> bool:
    return AUTH_ENABLED
