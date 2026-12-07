"""Message types: system / user / assistant ("ai") / tool."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

ROLES = ("system", "user", "assistant", "tool")
ROLE_ALIASES = {"human": "user", "ai": "assistant", "gpt": "assistant", "bot": "assistant",
                "function": "tool", "tool_response": "tool"}


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "arguments": self.arguments}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ToolCall":
        return cls(name=d["name"], arguments=d.get("arguments") or {})


@dataclass
class Message:
    role: str
    content: str = ""
    reasoning: str | None = None                       # assistant "thinking" text
    tool_calls: list[ToolCall] = field(default_factory=list)
    name: str | None = None                            # tool name, for role == "tool"

    def __post_init__(self) -> None:
        self.role = ROLE_ALIASES.get(self.role, self.role)
        if self.role not in ROLES:
            raise ValueError(f"Unknown role '{self.role}'. Use one of {ROLES}")

    # convenience constructors
    @classmethod
    def system(cls, content: str) -> "Message":
        return cls("system", content)

    @classmethod
    def user(cls, content: str) -> "Message":
        return cls("user", content)

    @classmethod
    def assistant(cls, content: str = "", reasoning: str | None = None,
                  tool_calls: list[ToolCall] | None = None) -> "Message":
        return cls("assistant", content, reasoning, tool_calls or [])

    @classmethod
    def tool(cls, content: str, name: str | None = None) -> "Message":
        return cls("tool", content, name=name)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.reasoning is not None:
            d["reasoning"] = self.reasoning
        if self.tool_calls:
            d["tool_calls"] = [c.to_dict() for c in self.tool_calls]
        if self.name:
            d["name"] = self.name
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Message":
        return cls(
            role=d["role"],
            content=d.get("content") or "",
            reasoning=d.get("reasoning"),
            tool_calls=[ToolCall.from_dict(c) for c in d.get("tool_calls", [])],
            name=d.get("name"),
        )
