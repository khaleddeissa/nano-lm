"""Answer-quality evaluation: held-out questions, checked automatically, per category.

python -m scripts.evaluate --checkpoint checkpoints/sft/model_fp16.safetensors --tokenizer data/tokenizer.json

Categories: knowledge_qa, yes_no_and_logic, grounded_qa, honesty_idk, multi_turn_memory, exact_tasks,
chat_and_safety, tool_use, tool_multi_step, tool_judgement, reasoning_steps (+ optional GSM8K).
Held-out = unseen phrasings and unseen names/cities (see docs/15_answer_quality.md).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from nano_lm.agent import AgentInput, NanoAgent
from nano_lm.chat import Message
from nano_lm.evaluation import build_quality_suite, format_report, run_suite
from nano_lm.inference import NanoEngine, SamplingParams


def eval_gsm8k(engine: NanoEngine, n: int) -> dict:
    from datasets import load_dataset
    agent = NanoAgent(engine, None)
    ds = load_dataset("openai/gsm8k", "main", split="test").select(range(n))
    correct = 0
    for ex in ds:
        gold = float(ex["answer"].split("####")[1].strip().replace(",", ""))
        out = agent.run(AgentInput([Message.user(ex["question"])], thinking=True,
                                   sampling=SamplingParams(temperature=0.0, max_new_tokens=512)))
        m = re.findall(r"answer is\s*\$?(-?[\d,]*\.?\d+)", out.message.content)
        try:
            correct += bool(m) and abs(float(m[-1].replace(",", "")) - gold) < 1e-4
        except ValueError:
            pass
    return {"n": n, "accuracy_%": round(100 * correct / n, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--n_skills", type=int, default=300)
    ap.add_argument("--n_tools", type=int, default=150)
    ap.add_argument("--n_reasoning", type=int, default=120)
    ap.add_argument("--gsm8k_n", type=int, default=0, help="optional real benchmark (needs internet); 0 = skip")
    ap.add_argument("--show", type=int, default=14)
    ap.add_argument("--out", default="eval_results.json")
    a = ap.parse_args()

    engine = NanoEngine.from_checkpoint(a.checkpoint, a.tokenizer)
    cases = build_quality_suite(a.n_skills, a.n_tools, a.n_reasoning)
    res = run_suite(engine, cases, show=a.show)
    print(format_report(res))
    if a.gsm8k_n:
        res["gsm8k"] = eval_gsm8k(engine, a.gsm8k_n)
        print("\nGSM8K:", res["gsm8k"])
    res["prompt_cache"] = vars(engine.prompt_cache.stats)
    Path(a.out).write_text(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
