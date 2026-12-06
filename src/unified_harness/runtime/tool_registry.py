from __future__ import annotations

from dataclasses import dataclass
import http.client
import inspect
import json
import subprocess
import time
from typing import Any, Callable
from urllib import error as urllib_error

from .config import RetryPolicy


DEFAULT_TOOL_RETRY = RetryPolicy(max_attempts=3, initial_backoff_seconds=0.5, max_backoff_seconds=8.0)


def _extract_status_code(exc: BaseException) -> int | None:
    if isinstance(exc, urllib_error.HTTPError):
        return int(exc.code)
    for attr in ("status_code", "status", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int) and 100 <= value <= 599:
            return value
    return None


def is_retryable_tool_error(exc: BaseException) -> tuple[bool, int | None]:
    """Classify whether a tool execution failure is a transient 429/5xx/timeout error."""
    # 本地 Python 子进程执行超时属于代码本身超时，不应盲目重试
    if isinstance(exc, subprocess.TimeoutExpired):
        return False, None
    status_code = _extract_status_code(exc)
    if status_code is not None:
        retryable = status_code in {408, 409, 425, 429} or 500 <= status_code <= 599
        return retryable, status_code
    explicit = getattr(exc, "retryable", None)
    if isinstance(explicit, bool):
        return explicit, None
    # 对网络超时、连接中断及临时 HTTP 断流执行指数退避重试
    if isinstance(exc, (TimeoutError, ConnectionError, urllib_error.URLError, http.client.HTTPException)):
        return True, None
    return False, None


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
    def __init__(
        self,
        tools: list[Tool] | None = None,
        *,
        version: str = "v1",
        retry: RetryPolicy | None = None,
    ) -> None:
        self.version = version
        self.retry = retry or DEFAULT_TOOL_RETRY
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool name: {tool.name}")
        self._tools[tool.name] = tool

    def schemas(self) -> list[dict[str, Any]]:
        return [self._tools[name].schema() for name in sorted(self._tools)]

    def execute(
        self,
        name: str,
        arguments: str | dict[str, Any],
        *,
        timeout: float | None = None,
        retry: RetryPolicy | None = None,
        on_retry: Callable[[dict[str, Any]], None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> Any:
        if name not in self._tools:
            raise KeyError(f"unknown tool: {name}")
        if isinstance(arguments, str):
            parsed = json.loads(arguments)
        else:
            parsed = arguments
        if not isinstance(parsed, dict):
            raise ValueError("tool arguments must be a JSON object")
        policy = retry or self.retry
        tool = self._tools[name]
        # 对 429/5xx/timeout 等瞬态故障执行指数退避重试
        for attempt in range(1, policy.max_attempts + 1):
            try:
                return tool.invoke(parsed, timeout=timeout)
            except Exception as exc:
                retryable, status_code = is_retryable_tool_error(exc)
                if not retryable or attempt >= policy.max_attempts:
                    raise
                delay = min(
                    policy.max_backoff_seconds,
                    policy.initial_backoff_seconds * (2 ** (attempt - 1)),
                )
                if on_retry is not None:
                    on_retry({
                        "tool_name": name,
                        "attempt": attempt,
                        "next_attempt": attempt + 1,
                        "delay_seconds": delay,
                        "error": f"{type(exc).__name__}: {exc}",
                        "status_code": status_code,
                    })
                if delay > 0:
                    sleep(delay)
        raise AssertionError("unreachable")

    def __len__(self) -> int:
        return len(self._tools)
