"""Build, tokenize and pack the SFT corpus (chat + reasoning + tool calling).

python -m scripts.prepare_sft_data --tokenizer data/tokenizer.json --out_dir data/sft
Add --no_hf to build only the synthetic parts (offline smoke test).
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from nano_lm.chat import encode_for_training, render_text
from nano_lm.data import SFTBuildConfig, SFTWriter, build_sft_conversations
from nano_lm.tokenizer import NanoTokenizer

from .prepare_pretrain_data import fingerprint_file


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--out_dir", default="data/sft")
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--eval_fraction", type=float, default=0.01)
    ap.add_argument("--smol_smoltalk", type=int, default=60_000, help="general chat from the sub-1B SmolTalk variant")
    ap.add_argument("--skills", type=int, default=90_000, help="verifiable knowledge/grounded/honesty/exact-task samples")
    ap.add_argument("--metamath", type=int, default=15_000)
    ap.add_argument("--synthetic_tools", type=int, default=30_000)
    ap.add_argument("--tool_max_distractors", type=int, default=3)
    ap.add_argument("--synthetic_reasoning", type=int, default=20_000)
    ap.add_argument("--identity", type=int, default=1_000)
    ap.add_argument("--no_hf", action="store_true", help="skip Hugging Face downloads (synthetic data only)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    tok = NanoTokenizer.load(a.tokenizer)
    cfg = SFTBuildConfig(smol_smoltalk=a.smol_smoltalk, metamathqa=a.metamath, gsm8k=True, skills=a.skills,
                         synthetic_tools=a.synthetic_tools, tool_max_distractors=a.tool_max_distractors, synthetic_reasoning=a.synthetic_reasoning,
                         identity=a.identity, seed=a.seed)

    convs = list(build_sft_conversations(cfg, use_hf=not a.no_hf))
    random.Random(a.seed).shuffle(convs)
    print(f"[sft-data] {len(convs):,} conversations collected; tokenizing...", flush=True)

    out = Path(a.out_dir)
    n_eval = max(1, int(len(convs) * a.eval_fraction))
    writers = {"train": SFTWriter(out / "train"), "eval": SFTWriter(out / "eval")}
    stats = defaultdict(lambda: {"kept": 0, "dropped_long": 0, "tokens": 0, "trained_tokens": 0})
    n_tr = 0
    for i, c in enumerate(convs):
        ids, mask = encode_for_training(c.messages, tok, c.tools, c.thinking)
        s = stats[c.source]
        if len(ids) > a.max_len:
            s["dropped_long"] += 1   # never truncate: a cut-off sample would teach the model to not stop
            continue
        writers["eval" if i < n_eval else "train"].add(ids, mask)
        s["kept"] += 1; s["tokens"] += len(ids); s["trained_tokens"] += sum(mask)
        n_tr += i >= n_eval
        if (i + 1) % 20_000 == 0:
            print(f"[sft-data] tokenized {i + 1:,}/{len(convs):,}", flush=True)
    for w in writers.values():
        w.close()

    # human-readable samples for eyeballing the exact training text
    with open(out / "samples.txt", "w") as f:
        by_src: dict[str, list] = defaultdict(list)
        for c in convs:
            by_src[c.source].append(c)
        for src, lst in sorted(by_src.items()):
            f.write(f"\n{'=' * 30} {src} (thinking={lst[0].thinking}) {'=' * 30}\n")
            f.write(render_text(lst[0].messages, lst[0].tools, lst[0].thinking) + "\n")

    meta = {"train_samples": n_tr, "eval_samples": n_eval, "max_len": a.max_len,
            "tokenizer_fingerprint": tok.fingerprint, "sources": stats,
            "data_fingerprint": fingerprint_file(out / "train" / "tokens.bin")}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    tot = sum(s["tokens"] for s in stats.values())
    print(f"done: {n_tr:,} train / {n_eval:,} eval samples, {tot / 1e6:.1f}M tokens total")
    for src, s in sorted(stats.items()):
        print(f"  {src:<45} kept={s['kept']:>7,} long_dropped={s['dropped_long']:>5,} tokens={s['tokens'] / 1e6:6.2f}M")


if __name__ == "__main__":
    main()
