"""Input / output types of the agent."""
from __future__ import annotations

from dataclasses import dataclass, field

from ..chat import Message, ToolCall
from ..inference import SamplingParams


@dataclass
class Usage:
    prompt_tokens: int = 0
    cached_tokens: int = 0       # prompt tokens served from the prompt cache
    completion_tokens: int = 0
    reasoning_tokens: int = 0    # completion tokens spent inside <think>
    rounds: int = 0              # model calls (1 + number of tool round-trips)

    def add(self, o: "Usage") -> None:
        self.prompt_tokens += o.prompt_tokens
        self.cached_tokens += o.cached_tokens
        self.completion_tokens += o.completion_tokens
        self.reasoning_tokens += o.reasoning_tokens
        self.rounds += o.rounds


@dataclass
class AgentInput:
    messages: list[Message]
    thinking: bool = False   # /no_think is the accurate default for a tiny model; use True for multi-step maths/puzzles
    sampling: SamplingParams = field(default_factory=SamplingParams)
    max_tool_rounds: int = 4


@dataclass
class AgentOutput:
    message: Message                      # final assistant message
    new_messages: list[Message]           # everything produced: assistant, tool, assistant, ...
    usage: Usage
    finish_reason: str                    # "stop" | "length" | "max_tool_rounds"
    warnings: list[str] = field(default_factory=list)


@dataclass
class AgentEvent:
    """One item of the streaming API. `type` is one of:
    thinking | text | tool_call | tool_result | done
    """
    type: str
    text: str = ""
    tool_call: ToolCall | None = None
    output: AgentOutput | None = None
