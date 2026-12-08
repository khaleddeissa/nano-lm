"""Interactive chat with streaming, thinking and tools.

python -m scripts.chat --checkpoint artifacts/sft/model_fp16.safetensors --tokenizer artifacts/tokenizer.json
Commands: /think  /nothink  /memory  /reset  /stats  /quit
"""
from __future__ import annotations

import argparse
import json

from nano_lm.agent import AgentInput, HistoryCompactor, NanoAgent
from nano_lm.chat import Message
from nano_lm.inference import NanoEngine, SamplingParams
from nano_lm.tools import builtin_registry, demo_registry

DIM, RESET, CYAN = "\033[90m", "\033[0m", "\033[36m"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--tools", choices=["demo", "builtin", "none"], default="demo")
    ap.add_argument("--think", action="store_true", help="start in /think mode (better for maths/puzzles)")
    ap.add_argument("--no_stream", action="store_true")
    ap.add_argument("--no_cache", action="store_true", help="disable the prompt cache")
    ap.add_argument("--system", default=None)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--thinking_budget", type=int, default=768)
    ap.add_argument("--no_history_summary", action="store_true",
                    help="disable host-side history summaries; old turns will be dropped at the context limit")
    ap.add_argument("--history_summary_tokens", type=int, default=128,
                    help="maximum tokens kept in the conversation memory note")
    ap.add_argument("--keep_recent_turns", type=int, default=4,
                    help="recent complete turns to keep verbatim when possible")
    a = ap.parse_args()

    engine = NanoEngine.from_checkpoint(a.checkpoint, a.tokenizer, use_prompt_cache=not a.no_cache)
    registry = {"demo": demo_registry, "builtin": builtin_registry, "none": lambda: None}[a.tools]()
    agent = NanoAgent(engine, registry)
    history_compactor = None if a.no_history_summary else HistoryCompactor(
        engine, max_summary_tokens=a.history_summary_tokens, keep_recent_turns=a.keep_recent_turns)
    sampling = SamplingParams(max_new_tokens=a.max_new_tokens, temperature=a.temperature, top_k=a.top_k,
                              top_p=a.top_p, thinking_budget=a.thinking_budget)
    thinking = a.think
    history: list[Message] = [Message.system(a.system)] if a.system else []
    history_mode = "off" if history_compactor is None else "on"
    print(f"nano-lm chat | {engine.model.cfg.name} | tools={a.tools} | thinking={thinking} | "
          f"stream={not a.no_stream} | history_summary={history_mode}")

    while True:
        try:
            text = input(f"\n{CYAN}you>{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text in ("/quit", "/exit"):
            break
        if text == "/reset":
            history = [Message.system(a.system)] if a.system else []
            if history_compactor:
                history_compactor.reset()
            engine.prompt_cache and engine.prompt_cache.clear()
            continue
        if text == "/memory":
            print(history_compactor.summary if history_compactor and history_compactor.summary else "(no compacted history)")
            continue
        if text in ("/think", "/nothink"):
            thinking = text == "/think"; print(f"thinking = {thinking}"); continue
        if text == "/stats":
            print(vars(engine.prompt_cache.stats) if engine.prompt_cache else "cache disabled"); continue

        history.append(Message.user(text))
        context_messages = history
        if history_compactor:
            context_messages = history_compactor.prepare(
                history, tools=registry, thinking=thinking, max_new_tokens=sampling.max_new_tokens)
            if history_compactor.last_compacted_turns:
                memory_tokens = len(engine.tokenizer.encode(history_compactor.summary))
                print(f"{DIM}[history] summarized {history_compactor.last_compacted_turns} older turn(s); "
                      f"memory={memory_tokens} tokens{RESET}")
        inp = AgentInput(context_messages, thinking=thinking, sampling=sampling)
        if a.no_stream:
            out = agent.run(inp)
            if out.message.reasoning:
                print(f"{DIM}[thinking] {out.message.reasoning}{RESET}")
            for m in out.new_messages:
                for c in m.tool_calls:
                    print(f"🔧 {c.name}({json.dumps(c.arguments)})")
                if m.role == "tool":
                    print(f"   ↳ {m.content}")
            print(f"nano> {out.message.content}")
        else:
            print("nano> ", end="", flush=True)
            out = None
            for ev in agent.run_stream(inp):
                if ev.type == "thinking":
                    print(f"{DIM}{ev.text}{RESET}", end="", flush=True)
                elif ev.type == "text":
                    print(ev.text, end="", flush=True)
                elif ev.type == "tool_call":
                    print(f"\n🔧 {ev.tool_call.name}({json.dumps(ev.tool_call.arguments)})", flush=True)
                elif ev.type == "tool_result":
                    print(f"   ↳ {ev.text}\nnano> ", end="", flush=True)
                elif ev.type == "done":
                    out = ev.output
            print()
        history.extend(out.new_messages)
        u = out.usage
        print(f"{DIM}[usage] prompt={u.prompt_tokens} (cached {u.cached_tokens}) completion={u.completion_tokens} "
              f"(thinking {u.reasoning_tokens}) rounds={u.rounds} finish={out.finish_reason}{RESET}")
        for w in out.warnings:
            print(f"[warn] {w}")


if __name__ == "__main__":
    main()
