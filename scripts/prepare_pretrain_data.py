"""Stream, tokenize and pack the pre-training corpus into uint16 .bin files.

python -m scripts.prepare_pretrain_data --tokenizer data/tokenizer.json --out_dir data/pretrain --target_tokens 300000000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

from nano_lm.data import TokenBinWriter
from nano_lm.data.sources import mixed_text_stream
from nano_lm.tokenizer import NanoTokenizer


def fingerprint_file(path: Path) -> str:
    h = hashlib.sha256(str(path.stat().st_size).encode())
    with open(path, "rb") as f:
        h.update(f.read(1 << 20))
        f.seek(max(0, path.stat().st_size - (1 << 20)))
        h.update(f.read())
    return h.hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--out_dir", default="data/pretrain")
    ap.add_argument("--target_tokens", type=int, default=300_000_000)
    ap.add_argument("--val_every", type=int, default=400, help="every Nth document goes to validation")
    ap.add_argument("--batch_docs", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    tok = NanoTokenizer.load(a.tokenizer)
    out = Path(a.out_dir)
    train_w, val_w = TokenBinWriter(out / "train.bin"), TokenBinWriter(out / "val.bin")
    per_source: Counter = Counter()
    batch: list[tuple[str, str, bool]] = []
    n_docs, t0, next_report = 0, time.time(), 10_000_000

    def flush() -> None:
        nonlocal next_report
        ids_list = tok.encode_batch([t for _, t, _ in batch])
        for (src, _, is_val), ids in zip(batch, ids_list):
            ids.append(tok.eos_id)                      # document separator
            (val_w if is_val else train_w).write(ids)
            per_source[src] += len(ids)
        batch.clear()
        if train_w.n >= next_report:
            rate = (train_w.n + val_w.n) / (time.time() - t0)
            print(f"[pretrain-data] {train_w.n / 1e6:,.0f}M / {a.target_tokens / 1e6:,.0f}M tokens "
                  f"({rate / 1e3:,.0f}k tok/s) {dict(per_source)}", flush=True)
            next_report += 10_000_000

    for src, text in mixed_text_stream(seed=a.seed):
        batch.append((src, text, n_docs % a.val_every == 0))
        n_docs += 1
        if len(batch) >= a.batch_docs:
            flush()
            if train_w.n >= a.target_tokens:
                break
    if batch:
        flush()
    train_w.close(); val_w.close()
    meta = {"train_tokens": train_w.n, "val_tokens": val_w.n, "docs": n_docs, "tokens_by_source": dict(per_source),
            "tokenizer_fingerprint": tok.fingerprint, "vocab_size": tok.vocab_size,
            "data_fingerprint": fingerprint_file(out / "train.bin")}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print("done:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
