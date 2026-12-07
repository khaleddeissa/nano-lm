"""The answer-quality suite: held-out phrasings, held-out names/cities, checkable expectations (docs/15)."""
from __future__ import annotations

from dataclasses import dataclass

from ..chat import Message
from ..data.records import Sample
from ..data.synthetic_qa import generate_skill_samples
from ..data.synthetic_reasoning import generate_reasoning_samples
from ..data.synthetic_tools import generate_tool_samples


@dataclass
class EvalCase:
    category: str
    messages: list[Message]
    thinking: bool
    tools: list[str] | None
    expect: dict
    source: str


def category_of(source: str) -> str:
    s = source.split("/", 1)[-1]
    if source.startswith("skills/"):
        if s.startswith(("kb_reverse", "kb_")):
            return "knowledge_qa"
        if s.startswith(("yesno", "odd_one")):
            return "yes_no_and_logic"
        if s.startswith("grounded"):
            return "grounded_qa"
        if s.startswith("abstain"):
            return "honesty_idk"
        if s.startswith(("mixed", "memory_far")):
            return "multi_turn_switch"      # long chats that change topic: answer the LATEST question
        if s.startswith(("memory", "followup")):
            return "multi_turn_memory"
        if s.startswith(("text_", "num_")):
            return "exact_tasks"
        return "chat_and_safety"
    if source.startswith("synthetic_tools/"):
        if s in ("missing_tool", "no_tool_needed", "tool_error"):
            return "tool_judgement"
        if s in ("parallel_weather", "weather_then_convert"):
            return "tool_multi_step"
        return "tool_use"
    return "reasoning_steps"


def _case(sample: Sample) -> EvalCase:
    msgs = sample.conv.messages
    last_user = max(i for i, m in enumerate(msgs) if m.role == "user")
    prompt = [m for m in msgs[:last_user + 1]]
    tools = [t["function"]["name"] for t in sample.conv.tools] if sample.conv.tools else None
    return EvalCase(category_of(sample.conv.source), prompt, sample.conv.thinking, tools, sample.expect, sample.conv.source)


def build_quality_suite(n_skills: int = 300, n_tools: int = 150, n_reasoning: int = 120, seed: int = 777) -> list[EvalCase]:
    """Fresh samples (seed differs from training) with held-out phrasings (split='eval')."""
    samples = (generate_skill_samples(n_skills, seed, "eval") + generate_tool_samples(n_tools, seed + 1, "eval")
               + generate_reasoning_samples(n_reasoning, seed + 2, "eval"))
    return [_case(s) for s in samples]
