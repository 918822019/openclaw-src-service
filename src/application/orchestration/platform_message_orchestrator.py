"""平台消息编排器：统一 authorize -> trigger -> route 主流程。"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional


logger = logging.getLogger(__name__)


@dataclass
class GroupRouteInput:
    """群消息路由输入。"""

    text: str
    reply_to: Optional[str] = None


AuthorizeFn = Callable[[Any], bool]
NormalizeGroupFn = Callable[[Any], Optional[GroupRouteInput]]
RouteFn = Callable[[Any, str, Optional[str]], Awaitable[None]]


class PlatformMessageOrchestrator:
    """平台入站消息统一编排。

    通过注入平台特化回调，实现统一流程：
    - private: authorize -> route
    - group: authorize -> normalize(trigger) -> route
    """

    def __init__(
        self,
        authorize_private: AuthorizeFn,
        authorize_group: AuthorizeFn,
        normalize_group: NormalizeGroupFn,
        route_private: RouteFn,
        route_group: RouteFn,
    ) -> None:
        self._authorize_private = authorize_private
        self._authorize_group = authorize_group
        self._normalize_group = normalize_group
        self._route_private = route_private
        self._route_group = route_group

    async def process(self, msg: Any) -> None:
        message_type = getattr(msg, "message_type", "private")
        if message_type == "private":
            if not self._authorize_private(msg):
                logger.info(
                    (
                        "平台消息丢弃: type=private "
                        "reason=unauthorized sender_id=%s session_key=%s"
                    ),
                    getattr(msg, "sender_id", ""),
                    getattr(msg, "session_key", ""),
                )
                return
            await self._route_private(msg, msg.text, None)
            return

        if not self._authorize_group(msg):
            logger.info(
                (
                    "平台消息丢弃: type=group "
                    "reason=unauthorized group_id=%s sender_id=%s "
                    "session_key=%s"
                ),
                getattr(msg, "group_id", ""),
                getattr(msg, "sender_id", ""),
                getattr(msg, "session_key", ""),
            )
            return

        group_input = self._normalize_group(msg)
        if group_input is None:
            text = str(getattr(msg, "text", "") or "")
            logger.info(
                (
                    "平台消息丢弃: type=group "
                    "reason=not_triggered at_bot=%s text_preview=%s "
                    "session_key=%s"
                ),
                getattr(msg, "at_bot", False),
                text[:80],
                getattr(msg, "session_key", ""),
            )
            return

        await self._route_group(msg, group_input.text, group_input.reply_to)
