from __future__ import annotations

from pathlib import Path
from typing import Any

from unified_harness.runtime.tool_registry import ToolRegistry

from .python import python_tool
from .search import search_tool
from .visit import visit_tool


def tools_from_dict(value: dict[str, Any]) -> ToolRegistry:
    data = dict(value.get("tools", value))
    version = str(data.get("version", "v1"))
    enabled = data.get("enabled", ["search", "visit", "python"])
    if not isinstance(enabled, list) or not all(isinstance(name, str) for name in enabled):
        raise ValueError("tools.enabled must be a list of tool names")
    if len(enabled) != len(set(enabled)):
        raise ValueError("tools.enabled contains duplicates")
    unknown = set(enabled) - {"search", "visit", "python"}
    if unknown:
        raise ValueError(f"unknown configured tools: {', '.join(sorted(unknown))}")

    builders = {
        "search": lambda: search_tool(**dict(data.get("search") or {})),
        "visit": lambda: visit_tool(**dict(data.get("visit") or {})),
        "python": lambda: python_tool(**dict(data.get("python") or {})),
    }
    return ToolRegistry([builders[name]() for name in enabled], version=version)


def tools_from_yaml(path: str | Path) -> ToolRegistry:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("PyYAML is required to load tool configuration") from exc
    with Path(path).open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream) or {}
    return tools_from_dict(value)
