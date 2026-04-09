"""工具抽象层 — 领域级工具契约，不依赖任何基础设施。

具体实现在 src/infrastructure/tools/ 下。
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class Tool(ABC):
    """工具抽象基类。子类须定义 name / description / parameters_schema / execute()。"""

    name: str = ""
    description: str = ""
    parameters_schema: Dict[str, Any] = {}

    @abstractmethod
    def execute(
        self, params: Dict[str, Any], context: Any = None
    ) -> Dict[str, Any]: ...

    def to_function_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema,
            },
        }


class ToolRegistry:
    """管理工具的注册、查找与 schema 导出。"""

    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if not tool.name:
            raise ValueError("工具必须定义 name 属性")
        if tool.name in self._tools:
            logger.warning("工具 '%s' 已存在, 将被覆盖", tool.name)
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def list_tools(self) -> List[Tool]:
        return list(self._tools.values())

    def list_names(self) -> List[str]:
        return list(self._tools.keys())

    def to_function_schemas(self) -> List[Dict[str, Any]]:
        return [t.to_function_schema() for t in self._tools.values()]

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)


GLOBAL_TOOL_REGISTRY = ToolRegistry()
