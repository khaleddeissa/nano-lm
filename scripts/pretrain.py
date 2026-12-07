"""Pre-train from scratch. Single GPU:  python -m scripts.pretrain ...
Two GPUs (Kaggle 2xT4):  torchrun --standalone --nproc_per_node=2 -m scripts.pretrain ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from nano_lm.config import get_config
from nano_lm.data import PretrainBatcher
from nano_lm.model import NanoLM
from nano_lm.tokenizer import NanoTokenizer
from nano_lm.training import TrainConfig, Trainer, cleanup, init_distributed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="nano-100m", help="preset: nano-tiny | nano-100m | nano-1b | nano-2b")
    ap.add_argument("--data_dir", default="data/pretrain")
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--out_dir", default="checkpoints/pretrain")
    ap.add_argument("--seq_len", type=int, default=2048)
    ap.add_argument("--micro_batch", type=int, default=2, help="sequences per GPU per forward")
    ap.add_argument("--grad_accum", type=int, default=16)
    ap.add_argument("--total_tokens", type=float, default=300e6)
    ap.add_argument("--max_steps", type=int, default=0, help="override total steps (debug)")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min_lr_ratio", type=float, default=0.1)
    ap.add_argument("--warmup_steps", type=int, default=100)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--save_every", type=int, default=100)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--hub_repo_id", default=None)
    ap.add_argument("--hub_every", type=int, default=500)
    ap.add_argument("--hub_public", action="store_true")
    ap.add_argument("--max_minutes", type=float, default=None, help="stop cleanly after this many minutes")
    ap.add_argument("--max_session_steps", type=int, default=None)
    ap.add_argument("--resume", default="auto", help="'auto' | 'none' | path to a .safetensors checkpoint")
    ap.add_argument("--grad_checkpoint", action="store_true", help="trade ~30%% speed for much less memory")
    ap.add_argument("--seed", type=int, default=1337)
    a = ap.parse_args()

    ctx = init_distributed()
    tok = NanoTokenizer.load(a.tokenizer)
    meta = json.loads((Path(a.data_dir) / "meta.json").read_text())
    if meta["tokenizer_fingerprint"] != tok.fingerprint:
        raise SystemExit("Tokenizer does not match the one used to build the data. Re-run data prep.")

    cfg = get_config(a.model, vocab_size=tok.vocab_size, max_seq_len=a.seq_len)
    model = NanoLM(cfg)
    batcher = PretrainBatcher(Path(a.data_dir) / "train.bin", Path(a.data_dir) / "val.bin", a.seq_len,
                              a.micro_batch, ctx.world_size, a.grad_accum, a.seed)
    tokens_per_step = batcher.global_batch * a.seq_len
    total_steps = a.max_steps or int(a.total_tokens // tokens_per_step)
    if ctx.is_main:
        print(f"model {cfg.name}: {model.num_parameters() / 1e6:.1f}M params | data {meta['train_tokens'] / 1e6:.0f}M tokens "
              f"| {tokens_per_step:,} tokens/step -> {total_steps} steps "
              f"({total_steps * tokens_per_step / 1e6:.0f}M tokens, {total_steps / batcher.steps_per_epoch:.2f} epochs)")

    tc = TrainConfig(stage="pretrain", output_dir=a.out_dir, total_steps=total_steps, warmup_steps=a.warmup_steps,
                     lr=a.lr, min_lr_ratio=a.min_lr_ratio, weight_decay=a.weight_decay, micro_batch=a.micro_batch,
                     grad_accum=a.grad_accum, seq_len=a.seq_len, seed=a.seed, log_every=a.log_every,
                     eval_every=a.eval_every, save_every=a.save_every, hub_every=a.hub_every,
                     max_minutes=a.max_minutes, max_session_steps=a.max_session_steps, hub_repo_id=a.hub_repo_id,
                     hub_private=not a.hub_public, grad_checkpoint=a.grad_checkpoint,
                     data_fingerprint=meta["data_fingerprint"], tokenizer_fingerprint=tok.fingerprint)
    trainer = Trainer(model, batcher, tc, ctx)
    if trainer.hub is not None:
        trainer.hub.upload_file_once(a.tokenizer, "tokenizer.json")

    resume = None
    latest = Path(a.out_dir) / "latest.safetensors"
    if a.resume == "auto" and latest.exists():
        resume = str(latest)
    elif a.resume not in ("auto", "none"):
        resume = a.resume
    trainer.fit(resume=resume)
    cleanup(ctx)


if __name__ == "__main__":
    main()
