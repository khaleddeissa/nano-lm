"""Run a suite through the real agent (tools, thinking, prompt cache) and report accuracy per category."""
from __future__ import annotations

import random
from collections import defaultdict

from ..agent import AgentInput, NanoAgent
from ..inference import ContextLengthExceeded, NanoEngine, SamplingParams
from ..tools import demo_registry
from .checks import check, check_appropriate
from .suites import EvalCase

GREEDY = SamplingParams(temperature=0.0, max_new_tokens=320, repetition_penalty=1.0, thinking_budget=320)


def run_suite(engine: NanoEngine, cases: list[EvalCase], show: int = 12, seed: int = 0) -> dict:
    reg = demo_registry()
    per = defaultdict(lambda: {"n": 0, "ok": 0, "app": 0, "fails": []})
    transcripts = []
    for c in cases:
        agent = NanoAgent(engine, reg.subset(c.tools) if c.tools else None)
        try:
            out = agent.run(AgentInput(list(c.messages), thinking=c.thinking, sampling=GREEDY, max_tool_rounds=3))
            ok, why = check(c.expect, out)
            app, app_why = check_appropriate(c.expect, c.messages[-1].content, out)
            answer = out.message.content
            calls = [(t.name, t.arguments) for m in out.new_messages for t in m.tool_calls]
        except ContextLengthExceeded as e:
            ok, why, answer, calls, app, app_why = False, f"context overflow: {e}", "", [], False, "context overflow"
        d = per[c.category]
        d["n"] += 1
        d["ok"] += ok
        d["app"] += app
        rec = {"category": c.category, "question": c.messages[-1].content[:160], "answer": answer[:200], "calls": calls[:2],
               "ok": ok, "appropriate": app, "why": why if ok or not app else why + " (but on-topic)" if app else why, "app_why": app_why}
        transcripts.append(rec)
        if not ok and len(d["fails"]) < 3:
            d["fails"].append(rec)
    total_n = sum(d["n"] for d in per.values())
    total_ok = sum(d["ok"] for d in per.values())
    total_app = sum(d["app"] for d in per.values())
    cats = {k: {"n": v["n"], "accuracy_%": round(100 * v["ok"] / v["n"], 1), "appropriate_%": round(100 * v["app"] / v["n"], 1)}
            for k, v in sorted(per.items())}
    rng = random.Random(seed)
    return {"overall_accuracy_%": round(100 * total_ok / max(1, total_n), 1),
            "overall_appropriate_%": round(100 * total_app / max(1, total_n), 1), "n": total_n, "categories": cats,
            "failures": {k: v["fails"] for k, v in per.items() if v["fails"]},
            "examples": rng.sample(transcripts, min(show, len(transcripts)))}


def format_report(res: dict) -> str:
    lines = [f"OVERALL  appropriate (on-topic, right kind of answer): {res['overall_appropriate_%']}%   exactly correct: {res['overall_accuracy_%']}%   (n={res['n']})", "",
             f"  {'category':<20}{'appropriate':>12}{'correct':>10}"]
    lines += [f"  {k:<20}{v['appropriate_%']:>11}%{v['accuracy_%']:>9}%   (n={v['n']})" for k, v in res["categories"].items()]
    lines += ["", "Sample transcripts (✔ correct, ~ appropriate but wrong, ✘ inappropriate):"]
    for e in res["examples"]:
        mark = "✔" if e["ok"] else ("~" if e["appropriate"] else "✘")
        lines.append(f" {mark} [{e['category']}] Q: {e['question']!r}\n      A: {e['answer']!r}" + (f"  calls={e['calls']}" if e["calls"] else "")
                     + ("" if e["ok"] else f"   <- {e['why']}"))
    return "\n".join(lines)
