"""Chat template: messages -> text/tokens, and model output -> structured message.

Format (ChatML, like GPT/Qwen; Hermes-style tool calls) -- see docs/07 and docs/09:

    <|im_start|>system
    {system text} {tools block} /think<|im_end|>
    <|im_start|>user
    {question}<|im_end|>
    <|im_start|>assistant
    <think>
    {reasoning}
    </think>

    {answer, or <tool_call>{json}</tool_call>}<|im_end|>
    <|im_start|>tool
    {"name": ..., "result": ...}<|im_end|>
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from ..tokenizer import NanoTokenizer
from .messages import Message, ToolCall

DEFAULT_SYSTEM_PROMPT = (
    "You are Nano, a small, helpful and honest assistant. "
    "Answer clearly and briefly. If you are not sure, say so."
)
THINK_FLAG = "/think"
NO_THINK_FLAG = "/no_think"
EMPTY_THINK = "<think>\n\n</think>\n\n"

TOOLS_PREAMBLE = (
    "# Tools\n\n"
    "You may call one or more functions to help with the user's request.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
)
TOOLS_POSTAMBLE = (
    "\n</tools>\n\n"
    "For each function call, return a json object with the function name and arguments "
    "within <tool_call></tool_call> XML tags:\n"
    '<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
)

Segment = tuple[str, bool]  # (text, trainable)


def build_system_text(system: str | None, tools: list[dict] | None, thinking: bool) -> str:
    text = (system or DEFAULT_SYSTEM_PROMPT).strip()
    if tools:
        block = "\n".join(json.dumps(t, ensure_ascii=False, separators=(",", ":")) for t in tools)
        text += "\n\n" + TOOLS_PREAMBLE + block + TOOLS_POSTAMBLE
    text += "\n\n" + (THINK_FLAG if thinking else NO_THINK_FLAG)
    return text


def assistant_body(m: Message, thinking: bool) -> str:
    """What the model is trained to produce for one assistant turn (before <|im_end|>)."""
    text = ""
    if thinking and m.reasoning is not None:
        r = m.reasoning.strip()
        text += f"<think>\n{r}\n</think>\n\n" if r else EMPTY_THINK
    pieces = []
    if m.content and m.content.strip():
        pieces.append(m.content.strip())
    for c in m.tool_calls:
        payload = json.dumps({"name": c.name, "arguments": c.arguments}, ensure_ascii=False)
        pieces.append(f"<tool_call>\n{payload}\n</tool_call>")
    return text + "\n".join(pieces)


def generation_header(thinking: bool) -> str:
    # In no-think mode the empty reasoning block is part of the *prompt*, so the model
    # never has to decide to skip thinking. In think mode the model opens <think> itself.
    return "<|im_start|>assistant\n" + ("" if thinking else EMPTY_THINK)


def render_segments(messages: list[Message], tools: list[dict] | None = None,
                    thinking: bool = True, add_generation_prompt: bool = False) -> list[Segment]:
    msgs = list(messages)
    system = None
    if msgs and msgs[0].role == "system":
        system = msgs.pop(0).content
    segs: list[Segment] = [
        ("<|im_start|>system\n", False),
        (build_system_text(system, tools, thinking), False),
        ("<|im_end|>\n", False),
    ]
    for m in msgs:
        if m.role in ("system", "user", "tool"):
            segs += [(f"<|im_start|>{m.role}\n", False), (m.content, False), ("<|im_end|>\n", False)]
        else:  # assistant: only these segments get a training loss
            segs += [(generation_header(thinking), False), (assistant_body(m, thinking), True),
                     ("<|im_end|>", True), ("\n", False)]
    if add_generation_prompt:
        segs.append((generation_header(thinking), False))
    return segs


def render_text(messages: list[Message], tools: list[dict] | None = None, thinking: bool = True,
                add_generation_prompt: bool = False) -> str:
    return "".join(t for t, _ in render_segments(messages, tools, thinking, add_generation_prompt))


def encode_chat(messages: list[Message], tokenizer: NanoTokenizer, tools: list[dict] | None = None,
                thinking: bool = True, add_generation_prompt: bool = False) -> list[int]:
    ids: list[int] = []
    for text, _ in render_segments(messages, tools, thinking, add_generation_prompt):
        ids += tokenizer.encode(text)
    return ids


def encode_for_training(messages: list[Message], tokenizer: NanoTokenizer, tools: list[dict] | None,
                        thinking: bool) -> tuple[list[int], list[int]]:
    """Returns (input_ids, mask) where mask[i] == 1 if token i is trained on."""
    ids: list[int] = []
    mask: list[int] = []
    segs = render_segments(messages, tools, thinking)
    for (_, trainable), t in zip(segs, tokenizer.encode_batch([s for s, _ in segs])):  # same result as encode(), faster
        ids += t
        mask += [1 if trainable else 0] * len(t)
    return ids, mask


# ---------------------------------------------------------------- parsing
@dataclass
class ParsedAssistant:
    reasoning: str | None = None
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


_TOOL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def parse_tool_call_json(raw: str) -> ToolCall:
    obj: Any = json.loads(raw)
    if not isinstance(obj, dict) or "name" not in obj:
        raise ValueError("tool call must be an object with a 'name'")
    args = obj.get("arguments", {})
    if isinstance(args, str):
        args = json.loads(args)
    if not isinstance(args, dict):
        raise ValueError("'arguments' must be an object")
    return ToolCall(name=str(obj["name"]), arguments=args)


def parse_assistant_text(text: str) -> ParsedAssistant:
    """Inverse of ``assistant_body`` for a complete (non-streamed) generation."""
    out = ParsedAssistant()
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    if "</think>" in text:
        head, text = text.split("</think>", 1)
        out.reasoning = head.replace("<think>", "").strip()
    elif text.lstrip().startswith("<think>"):  # unfinished thinking (hit max tokens)
        out.reasoning = text.replace("<think>", "").strip()
        return out
    for raw in _TOOL_RE.findall(text):
        try:
            out.tool_calls.append(parse_tool_call_json(raw))
        except (ValueError, json.JSONDecodeError) as e:
            out.errors.append(f"invalid tool call: {e}")
    out.content = _TOOL_RE.sub("", text).strip()
    return out
