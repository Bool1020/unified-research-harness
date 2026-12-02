from .python import python_tool
from .search import search_tool
from .visit import visit_tool
from .config import tools_from_dict, tools_from_yaml

__all__ = [
    "default_tools", "python_tool", "search_tool", "tools_from_dict",
    "tools_from_yaml", "visit_tool",
]


def default_tools():
    from unified_harness.runtime.tool_registry import ToolRegistry
    return ToolRegistry([search_tool(), visit_tool(), python_tool()])
