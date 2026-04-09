"""任务领域模型 — Task / TaskResult / TaskStatus 数据结构。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    BLOCKED = "blocked"


@dataclass
class TaskResult:
    task_id: str
    status: TaskStatus
    exit_code: int = -1
    output: str = ""
    error: str = ""


@dataclass
class Task:
    task_id: str
    description: str
    command: str
    agent_class: Optional[str] = None
    agent_type: str = "shell"  # shell / agent / codeact / host / host_codeact
    task_params: Dict[str, Any] = field(default_factory=dict)
    mount_requests: list[Dict[str, str]] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)
    timeout: int = 60
    status: TaskStatus = TaskStatus.PENDING
    llm_strategy: str = "local_first"
    extra_tools: Optional[List[Any]] = None
