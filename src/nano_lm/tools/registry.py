"""Tool registry: declare Python functions the model may call (docs/09)."""
from __future__ import annotations

import inspect
import typing
from dataclasses import dataclass
from typing import Any, Callable

from ..chat.messages import ToolCall
from .formatting import format_tool_response

_PY2JSON = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


def _parse_arg_docs(doc: str) -> dict[str, str]:
    out, in_args = {}, False
    for line in (doc or "").splitlines():
        s = line.strip()
        if s.lower().startswith("args:"):
            in_args = True
            continue
        if in_args and ":" in s:
            k, v = s.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def schema_from_function(fn: Callable, name: str | None = None, description: str | None = None) -> dict:
    """Build an OpenAI-style function schema from type hints + docstring."""
    sig, hints = inspect.signature(fn), typing.get_type_hints(fn)
    doc = inspect.getdoc(fn) or ""
    arg_docs = _parse_arg_docs(doc)
    props, required = {}, []
    for pname, p in sig.parameters.items():
        prop: dict[str, Any] = {"type": _PY2JSON.get(hints.get(pname, str), "string")}
        if pname in arg_docs:
            prop["description"] = arg_docs[pname]
        props[pname] = prop
        if p.default is inspect.Parameter.empty:
            required.append(pname)
    return {
        "type": "function",
        "function": {
            "name": name or fn.__name__,
            "description": description or (doc.split("\n\n")[0].split("Args:")[0].strip()),
            "parameters": {"type": "object", "properties": props, "required": required},
        },
    }


@dataclass
class Tool:
    name: str
    schema: dict
    fn: Callable[..., Any]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def register(self, fn: Callable, name: str | None = None, description: str | None = None,
                 schema: dict | None = None) -> Callable:
        schema = schema or schema_from_function(fn, name, description)
        tool_name = schema["function"]["name"]
        self._tools[tool_name] = Tool(tool_name, schema, fn)
        return fn

    def tool(self, name: str | None = None, description: str | None = None) -> Callable:
        """Decorator: ``@registry.tool()``."""
        def deco(fn: Callable) -> Callable:
            return self.register(fn, name, description)
        return deco

    def subset(self, names: list[str]) -> "ToolRegistry":
        """A registry with only these tools (fewer tools = shorter prompt)."""
        sub = ToolRegistry()
        sub._tools = {n: self._tools[n] for n in names if n in self._tools}
        return sub

    def schemas(self) -> list[dict]:
        return [t.schema for t in self._tools.values()]

    def execute(self, call: ToolCall) -> str:
        """Run a call and return the string that goes into the `tool` message. Never raises."""
        tool = self._tools.get(call.name)
        if tool is None:
            return format_tool_response(call.name, error=f"unknown tool '{call.name}'")
        try:
            return format_tool_response(call.name, result=tool.fn(**call.arguments))
        except Exception as e:  # tools are untrusted-input code paths: report, don't crash
            return format_tool_response(call.name, error=f"{type(e).__name__}: {e}")
