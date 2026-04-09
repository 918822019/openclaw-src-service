"""Condenser — 对话上下文压缩器。当历史超 token 限制时，自动摘要早期事件。"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

DEFAULT_MAX_TOKENS = 4096


def estimate_tokens(text: str, model: str = "") -> int:
    from src.infrastructure.llm.tokenizer import count_tokens

    return count_tokens(text, model)


def estimate_messages_tokens(messages: List[Dict[str, str]], model: str = "") -> int:
    from src.infrastructure.llm.tokenizer import count_messages_tokens

    return count_messages_tokens(messages, model)


class Condenser:
    """在 token 超限时，保留 system prompt + 最新 N 条，压缩其余为摘要。"""

    def __init__(
        self, max_tokens: int = DEFAULT_MAX_TOKENS, keep_recent: int = 6
    ) -> None:
        self.max_tokens = max_tokens
        self.keep_recent = keep_recent
        self.llm: Any = None  # 可选：注入 HybridRouter 用于 LLM 摘要

    def condense(self, messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
        if not messages or len(messages) <= self.keep_recent + 1:
            return messages
        total = estimate_messages_tokens(messages)
        if total <= self.max_tokens:
            return messages

        logger.info("上下文超限 (%d > %d tokens), 开始压缩", total, self.max_tokens)

        system_msgs = [m for m in messages if m.get("role") == "system"]
        other_msgs = [m for m in messages if m.get("role") != "system"]

        if len(other_msgs) <= self.keep_recent:
            return messages

        to_compress = other_msgs[: -self.keep_recent]
        to_keep = other_msgs[-self.keep_recent :]
        summary = self._summarize(to_compress)
        result = (
            system_msgs
            + [{"role": "user", "content": f"[历史摘要] {summary}"}]
            + to_keep
        )
        logger.info("压缩完成: %d → %d tokens", total, estimate_messages_tokens(result))
        return result

    def _summarize(self, messages: List[Dict[str, str]]) -> str:
        return (
            self._llm_summarize(messages)
            if self.llm
            else self._simple_summarize(messages)
        )

    def _simple_summarize(self, messages: List[Dict[str, str]]) -> str:
        lines = [
            f"[{m.get('role', '?')}] {m.get('content', '')[:50]}..." for m in messages
        ]
        return "\n".join(lines[-10:])

    def _llm_summarize(self, messages: List[Dict[str, str]]) -> str:
        from src.domain.llm import LLMRequest, Message, ModelCapability

        content = "\n".join(
            f"[{m.get('role','user')}]: {m.get('content','')[:200]}" for m in messages
        )
        try:
            resp = self.llm.chat(
                LLMRequest(
                    messages=[
                        Message(
                            role="system",
                            content="请用 100 字以内摘要以下对话历史的关键信息:",
                        ),
                        Message(role="user", content=content),
                    ],
                    require_capability=ModelCapability.BASIC,
                    max_tokens=256,
                )
            )
            return resp.content.strip()
        except Exception as e:
            logger.warning("LLM 摘要失败, 回退到简单摘要: %s", e)
            return self._simple_summarize(messages)
