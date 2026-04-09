"""LLM 领域接口 — 统一本地/云端模型调用的抽象契约，不依赖任何基础设施。

具体实现在 src/infrastructure/llm/ 下。
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterator, Optional


class ModelCapability(str, Enum):
    """模型能力等级，用于路由决策。"""

    BASIC = "basic"
    STANDARD = "standard"
    ADVANCED = "advanced"


@dataclass
class Message:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass
class LLMRequest:
    messages: list[Message]
    model: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 2048
    require_capability: ModelCapability = ModelCapability.BASIC
    metadata: dict[str, Any] = field(default_factory=dict)
    tools: Optional[list[dict[str, Any]]] = None

    def to_api_messages(self) -> list[dict[str, str]]:
        return [{"role": m.role, "content": m.content} for m in self.messages]


@dataclass
class StreamChunk:
    content: str
    model: str = ""
    provider: str = ""
    finish_reason: Optional[str] = None


@dataclass
class LLMResponse:
    content: str
    model: str
    provider: str
    usage: dict[str, int] = field(default_factory=dict)
    latency_ms: float = 0.0
    finish_reason: str = "stop"
    metadata: dict[str, Any] = field(default_factory=dict)
    tool_calls: Optional[list[dict[str, Any]]] = None


class LLMProvider(ABC):
    """LLM 提供者抽象基类。"""

    @property
    @abstractmethod
    def provider_name(self) -> str: ...

    @property
    @abstractmethod
    def capability(self) -> ModelCapability: ...

    @abstractmethod
    def chat(self, request: LLMRequest) -> LLMResponse: ...

    def chat_stream(self, request: LLMRequest) -> Iterator[StreamChunk]:
        resp = self.chat(request)
        yield StreamChunk(
            content=resp.content,
            model=resp.model,
            provider=resp.provider,
            finish_reason=resp.finish_reason,
        )

    @abstractmethod
    def is_available(self) -> bool: ...

    def _measure_latency(self, func, *args, **kwargs):
        start = time.monotonic()
        result = func(*args, **kwargs)
        return result, (time.monotonic() - start) * 1000
