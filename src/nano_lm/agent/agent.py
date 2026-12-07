"""The agent loop: generate -> (maybe) call tools -> generate again (docs/09, 10)."""
from __future__ import annotations

from typing import Iterator

from ..chat import Message, ToolCall, encode_chat, parse_tool_call_json
from ..inference import NanoEngine
from ..tools import ToolRegistry
from .models import AgentEvent, AgentInput, AgentOutput, Usage


class _Segment:
    """Strips leading whitespace at the start of a streamed segment (e.g. the newlines after <think>)."""

    def __init__(self) -> None:
        self.started = False

    def clean(self, text: str) -> str:
        if self.started:
            return text
        text = text.lstrip()
        self.started = bool(text)
        return text


class NanoAgent:
    def __init__(self, engine: NanoEngine, tools: ToolRegistry | None = None) -> None:
        self.engine = engine
        self.tokenizer = engine.tokenizer
        self.tools = tools

    # ------------------------------------------------------------------ public API
    def run(self, inp: AgentInput) -> AgentOutput:
        """Non-streaming mode: same loop, returns only the final result."""
        out = None
        for ev in self.run_stream(inp):
            if ev.type == "done":
                out = ev.output
        assert out is not None
        return out

    def run_stream(self, inp: AgentInput) -> Iterator[AgentEvent]:
        """Streaming mode: yields thinking/text deltas, tool calls and tool results as they happen."""
        messages = list(inp.messages)
        new_messages: list[Message] = []
        usage = Usage()
        warnings: list[str] = []
        schemas = self.tools.schemas() if self.tools is not None and len(self.tools) else None
        finish = "stop"
        final = Message.assistant("")

        for round_i in range(inp.max_tool_rounds + 1):
            prompt_ids = self._fit_context(messages, schemas, inp)
            assistant: Message | None = None
            round_usage = Usage(rounds=1)
            for ev in self._stream_round(prompt_ids, inp, round_usage, warnings):
                if isinstance(ev, Message):
                    assistant = ev
                else:
                    yield ev
            assert assistant is not None
            usage.add(round_usage)
            messages.append(assistant)
            new_messages.append(assistant)
            final = assistant

            if self._last_finish in ("length", "repetition"):
                finish = self._last_finish
                break
            if not assistant.tool_calls:
                break
            if round_i == inp.max_tool_rounds:
                finish = "max_tool_rounds"
                break
            for call in assistant.tool_calls:
                result = self.tools.execute(call) if self.tools is not None else \
                    '{"name": "%s", "error": "no tools available"}' % call.name
                tool_msg = Message.tool(result, name=call.name)
                messages.append(tool_msg)
                new_messages.append(tool_msg)
                yield AgentEvent("tool_result", text=result, tool_call=call)

        yield AgentEvent("done", output=AgentOutput(final, new_messages, usage, finish, warnings))

    # ------------------------------------------------------------------ internals
    def _fit_context(self, messages: list[Message], schemas, inp: AgentInput) -> list[int]:
        """Encode the conversation; if it is too long drop the oldest turns (keep the system message)."""
        msgs = list(messages)
        reserve = min(inp.sampling.max_new_tokens, self.engine.max_context // 4)
        while True:
            ids = encode_chat(msgs, self.tokenizer, schemas, inp.thinking, add_generation_prompt=True)
            if len(ids) + reserve <= self.engine.max_context:
                return ids
            start = 1 if msgs and msgs[0].role == "system" else 0
            nxt = next((i for i in range(start + 1, len(msgs)) if msgs[i].role == "user"), None)
            if nxt is None:
                return ids  # nothing left to drop; the engine will raise a clear error
            msgs = msgs[:start] + msgs[nxt:]

    def _stream_round(self, prompt_ids: list[int], inp: AgentInput, usage: Usage,
                      warnings: list[str]) -> Iterator[AgentEvent | Message]:
        """One model call. Splits the token stream into thinking / answer / tool-call parts
        by watching for the special marker tokens (they are single tokens, so this is exact)."""
        from ..inference import GenerationStats

        tk = self.tokenizer
        stats = GenerationStats()
        sd = tk.stream_decoder()
        state = "answer"  # no-think prompts already contain the empty <think> block
        seg = _Segment()
        reasoning: list[str] = []
        content: list[str] = []
        call_buf: list[str] = []
        calls: list[ToolCall] = []
        had_think = False

        def emit(text: str) -> Iterator[AgentEvent]:
            if not text:
                return
            if state == "thinking":
                text = seg.clean(text)
                if text:
                    reasoning.append(text)
                    yield AgentEvent("thinking", text=text)
            elif state == "answer":
                text = seg.clean(text)
                if text:
                    content.append(text)
                    yield AgentEvent("text", text=text)
            else:
                call_buf.append(text)

        for tid in self.engine.stream_tokens(prompt_ids, inp.sampling, stats):
            if tid == tk.think_start_id:
                yield from emit(sd.flush())
                state, seg, had_think = "thinking", _Segment(), True
            elif tid == tk.think_end_id:
                yield from emit(sd.flush())
                state, seg = "answer", _Segment()
            elif tid == tk.tool_call_start_id:
                yield from emit(sd.flush())
                state, call_buf = "tool_call", []
            elif tid == tk.tool_call_end_id:
                call_buf.append(sd.flush())
                raw = "".join(call_buf).strip()
                try:
                    call = parse_tool_call_json(raw)
                    calls.append(call)
                    yield AgentEvent("tool_call", tool_call=call)
                except ValueError as e:  # includes JSONDecodeError
                    warnings.append(f"invalid tool call ({e}): {raw[:80]}")
                state, seg = "answer", _Segment()
            else:
                if state == "thinking":
                    usage.reasoning_tokens += 1
                yield from emit(sd.push(tid))
        yield from emit(sd.flush())

        usage.prompt_tokens += stats.prompt_tokens
        usage.cached_tokens += stats.cached_tokens
        usage.completion_tokens += stats.completion_tokens
        self._last_finish = stats.finish_reason
        yield Message.assistant(
            content="".join(content).strip(),
            reasoning="".join(reasoning).strip() if had_think else None,
            tool_calls=calls,
        )
