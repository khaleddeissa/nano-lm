import json

import torch

from nano_lm.agent import AgentInput, NanoAgent
from nano_lm.chat import Message
from nano_lm.config import get_config
from nano_lm.inference import NanoEngine, SamplingParams
from nano_lm.inference.engine import GenerationStats
from nano_lm.model import NanoLM
from nano_lm.tools import builtin_registry


class ScriptedEngine(NanoEngine):
    """A real engine whose token stream is replaced by a script (a random model can't call tools)."""

    def __init__(self, tok, scripts):
        torch.manual_seed(0)
        super().__init__(NanoLM(get_config("nano-tiny", vocab_size=tok.vocab_size)), tok,
                         device="cpu", dtype=torch.float32)
        self.scripts, self.seen_prompts = list(scripts), []

    def stream_tokens(self, prompt_ids, params=None, stats=None):
        self.seen_prompts.append(list(prompt_ids))
        text = self.scripts.pop(0)
        stats = stats if stats is not None else GenerationStats()
        stats.prompt_tokens, stats.finish_reason = len(prompt_ids), "stop"
        for t in self.tokenizer.encode(text):
            stats.completion_tokens += 1
            yield t


CALL = ('<think>\nI need exact math, use the calculator.\n</think>\n\n'
        '<tool_call>\n{"name": "calculator", "arguments": {"expression": "6*7"}}\n</tool_call>')
FINAL = '<think>\nThe tool says 42.\n</think>\n\n6 times 7 is 42.'


def test_tool_loop_end_to_end(tok):
    eng = ScriptedEngine(tok, [CALL, FINAL])
    agent = NanoAgent(eng, builtin_registry())
    out = agent.run(AgentInput([Message.user("What is 6*7?")], thinking=True))

    assert out.finish_reason == "stop" and out.usage.rounds == 2
    assert [m.role for m in out.new_messages] == ["assistant", "tool", "assistant"]
    first, tool_msg, last = out.new_messages
    assert first.reasoning == "I need exact math, use the calculator."
    assert first.tool_calls[0].name == "calculator"
    assert json.loads(tool_msg.content) == {"name": "calculator", "result": 42}
    assert last.content == "6 times 7 is 42." and out.message is last
    assert out.usage.reasoning_tokens > 0

    # the 2nd prompt must contain the tool result and the tools block
    second = tok.decode(eng.seen_prompts[1])
    assert '"result": 42' in second and "<tools>" in second and "<tool_call>" in second


def test_streaming_events_and_no_think_mode(tok):
    eng = ScriptedEngine(tok, [CALL, "6 times 7 is 42."])
    agent = NanoAgent(eng, builtin_registry())
    events = list(agent.run_stream(AgentInput([Message.user("6*7?")], thinking=False)))
    types = [e.type for e in events]
    assert types[-1] == "done" and "tool_call" in types and "tool_result" in types
    assert "".join(e.text for e in events if e.type == "text") == "6 times 7 is 42."
    assert "".join(e.text for e in events if e.type == "thinking").startswith("I need exact math")
    assert tok.decode(eng.seen_prompts[0]).endswith("<think>\n\n</think>\n\n")  # prefilled empty think


def test_invalid_tool_json_becomes_warning(tok):
    eng = ScriptedEngine(tok, ["<tool_call>\n{oops}\n</tool_call>"])
    out = NanoAgent(eng, builtin_registry()).run(AgentInput([Message.user("hi")]))
    assert out.warnings and not out.message.tool_calls and out.usage.rounds == 1


def test_unknown_tool_and_tool_error_are_returned_to_model(tok):
    bad = '<tool_call>\n{"name": "calculator", "arguments": {"expression": "1/0"}}\n</tool_call>'
    eng = ScriptedEngine(tok, [bad, "Sorry, I cannot divide by zero."])
    out = NanoAgent(eng, builtin_registry()).run(AgentInput([Message.user("1/0?")], thinking=False))
    assert "error" in json.loads(out.new_messages[1].content)
    assert out.message.content.startswith("Sorry")


def test_max_tool_rounds_stops_loops(tok):
    eng = ScriptedEngine(tok, [CALL] * 5)
    out = NanoAgent(eng, builtin_registry()).run(AgentInput([Message.user("x")], max_tool_rounds=2))
    assert out.finish_reason == "max_tool_rounds" and out.usage.rounds == 3


def test_old_turns_are_dropped_when_context_is_full(tok):
    eng = ScriptedEngine(tok, ["ok"])
    history = [Message.system("sys")]
    for i in range(80):
        history += [Message.user("word " * 20 + str(i)), Message.assistant("answer " * 20)]
    history.append(Message.user("final question"))
    NanoAgent(eng, None).run(AgentInput(history, thinking=False, sampling=SamplingParams(max_new_tokens=64)))
    sent = eng.seen_prompts[0]
    assert len(sent) + 64 <= eng.max_context
    text = tok.decode(sent)
    assert "final question" in text and "sys" in text


def test_real_model_end_to_end_runs(tok):
    """Smoke test with real (random) weights: streaming and non-streaming both complete."""
    torch.manual_seed(0)
    cfg = get_config("nano-tiny", vocab_size=tok.vocab_size, max_seq_len=2048)  # tiny tokenizer => long tool block
    eng = NanoEngine(NanoLM(cfg), tok, device="cpu", dtype=torch.float32)
    agent = NanoAgent(eng, builtin_registry())
    inp = AgentInput([Message.user("hello")], thinking=False, sampling=SamplingParams(max_new_tokens=12, temperature=0.0))
    out = agent.run(inp)
    streamed = [e for e in agent.run_stream(inp) if e.type == "done"][0].output
    assert out.message.content == streamed.message.content
    assert streamed.usage.cached_tokens > 0       # second call reused the first call's prompt
