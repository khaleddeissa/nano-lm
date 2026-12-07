"""A training conversation and JSONL helpers."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from ..chat import Message


@dataclass
class Conversation:
    messages: list[Message]          # may start with a system message
    tools: list[dict] | None = None  # tool schemas shown in the system prompt
    thinking: bool = False           # True -> "/think" mode, False -> "/no_think"
    source: str = "unknown"

    def to_dict(self) -> dict:
        return {"messages": [m.to_dict() for m in self.messages], "tools": self.tools,
                "thinking": self.thinking, "source": self.source}

    @classmethod
    def from_dict(cls, d: dict) -> "Conversation":
        return cls([Message.from_dict(m) for m in d["messages"]], d.get("tools"),
                   bool(d.get("thinking", False)), d.get("source", "unknown"))


@dataclass
class Sample:
    """A training conversation plus a machine-checkable expectation (used by the evaluation suite).

    expect keys (all optional): contains (all must appear), any_of, abstain, yes/no, calls
    (first assistant turn's tool calls), final_contains, number, think_required.
    """
    conv: Conversation
    expect: dict


def write_jsonl(path: str | Path, convs: Iterable[Conversation]) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for c in convs:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> Iterator[Conversation]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield Conversation.from_dict(json.loads(line))
