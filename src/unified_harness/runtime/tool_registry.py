from __future__ import annotations

from dataclasses import dataclass
import inspect
import json
from typing import Any, Callable


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }

    def invoke(self, arguments: dict[str, Any], *, timeout: float | None = None) -> Any:
        signature = inspect.signature(self.handler)
        if "_timeout" in signature.parameters:
            return self.handler(**arguments, _timeout=timeout)
        return self.handler(**arguments)


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None, *, version: str = "v1") -> None:
        self.version = version
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool name: {tool.name}")
        self._tools[tool.name] = tool

    def schemas(self) -> list[dict[str, Any]]:
        return [self._tools[name].schema() for name in sorted(self._tools)]

    def execute(self, name: str, arguments: str | dict[str, Any], *, timeout: float | None = None) -> Any:
        if name not in self._tools:
            raise KeyError(f"unknown tool: {name}")
        if isinstance(arguments, str):
            parsed = json.loads(arguments)
        else:
            parsed = arguments
        if not isinstance(parsed, dict):
            raise ValueError("tool arguments must be a JSON object")
        return self._tools[name].invoke(parsed, timeout=timeout)

    def __len__(self) -> int:
        return len(self._tools)
