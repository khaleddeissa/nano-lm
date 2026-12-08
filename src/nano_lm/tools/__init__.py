from .builtin import builtin_registry, calculator, get_current_time, unit_converter
from .demo import demo_registry
from .formatting import format_tool_response
from .registry import Tool, ToolRegistry, schema_from_function
from .web_search import web_search


def web_search_registry() -> ToolRegistry:
    """Return the real web-search tool alongside the standard built-ins."""
    reg = builtin_registry()
    reg.register(web_search)
    return reg

__all__ = [
    "Tool",
    "ToolRegistry",
    "builtin_registry",
    "calculator",
    "demo_registry",
    "format_tool_response",
    "get_current_time",
    "schema_from_function",
    "unit_converter",
    "web_search",
    "web_search_registry",
]
