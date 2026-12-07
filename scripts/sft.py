"""Supervised fine-tuning (chat, thinking, tool calling). Same launch style as pretrain.

torchrun --standalone --nproc_per_node=2 -m scripts.sft --init_from checkpoints/pretrain/model_fp16.safetensors ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from nano_lm.config import ModelConfig
from nano_lm.data import SFTBatcher, SFTDataset
from nano_lm.model import NanoLM, read_metadata
from nano_lm.tokenizer import NanoTokenizer
from nano_lm.training import TrainConfig, Trainer, cleanup, init_distributed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--init_from", required=True,
                    help="pre-trained .safetensors (config is read from it), or 'none' to train from scratch "
                         "(small CPU-sized models / ablations; use with --model and --seq_len)")
    ap.add_argument("--model", default="nano-mini", help="preset, only used with --init_from none")
    ap.add_argument("--seq_len", type=int, default=1024, help="context window, only used with --init_from none")
    ap.add_argument("--data_dir", default="data/sft")
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--out_dir", default="checkpoints/sft")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--micro_batch", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min_lr_ratio", type=float, default=0.1)
    ap.add_argument("--warmup_steps", type=int, default=100)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--save_every", type=int, default=200)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--hub_repo_id", default=None)
    ap.add_argument("--hub_every", type=int, default=1000)
    ap.add_argument("--hub_public", action="store_true")
    ap.add_argument("--max_minutes", type=float, default=None)
    ap.add_argument("--max_session_steps", type=int, default=None)
    ap.add_argument("--resume", default="auto")
    ap.add_argument("--grad_checkpoint", action="store_true")
    ap.add_argument("--seed", type=int, default=1337)
    a = ap.parse_args()

    ctx = init_distributed()
    tok = NanoTokenizer.load(a.tokenizer)
    meta = json.loads((Path(a.data_dir) / "meta.json").read_text())
    if meta["tokenizer_fingerprint"] != tok.fingerprint:
        raise SystemExit("Tokenizer does not match the one used to build the SFT data.")
    if a.init_from == "none":
        from nano_lm.config import get_config
        cfg = get_config(a.model, vocab_size=tok.vocab_size, max_seq_len=a.seq_len)
    else:
        cfg = ModelConfig.from_dict(json.loads(read_metadata(a.init_from)["config"]))
    model = NanoLM(cfg)

    train_ds = SFTDataset(Path(a.data_dir) / "train")
    eval_ds = SFTDataset(Path(a.data_dir) / "eval")
    batcher = SFTBatcher(train_ds, eval_ds, cfg.max_seq_len, a.micro_batch, ctx.world_size, a.grad_accum,
                         tok.pad_id, a.seed)
    total_steps = a.max_steps or int(batcher.steps_per_epoch * a.epochs)
    if ctx.is_main:
        print(f"SFT {cfg.name}: {len(train_ds):,} samples, {batcher.steps_per_epoch} steps/epoch -> {total_steps} steps")

    tc = TrainConfig(stage="sft", output_dir=a.out_dir, total_steps=total_steps, warmup_steps=a.warmup_steps,
                     lr=a.lr, min_lr_ratio=a.min_lr_ratio, weight_decay=a.weight_decay, micro_batch=a.micro_batch,
                     grad_accum=a.grad_accum, seq_len=cfg.max_seq_len, seed=a.seed, log_every=a.log_every,
                     eval_every=a.eval_every, save_every=a.save_every, hub_every=a.hub_every,
                     max_minutes=a.max_minutes, max_session_steps=a.max_session_steps, hub_repo_id=a.hub_repo_id,
                     hub_private=not a.hub_public, grad_checkpoint=a.grad_checkpoint,
                     data_fingerprint=meta["data_fingerprint"], tokenizer_fingerprint=tok.fingerprint)
    trainer = Trainer(model, batcher, tc, ctx)
    if trainer.hub is not None:
        trainer.hub.upload_file_once(a.tokenizer, "tokenizer.json")

    latest = Path(a.out_dir) / "latest.safetensors"
    resume = str(latest) if (a.resume == "auto" and latest.exists()) else (None if a.resume in ("auto", "none") else a.resume)
    trainer.fit(resume=resume, init_from=None if (resume or a.init_from == 'none') else a.init_from)
    cleanup(ctx)


if __name__ == "__main__":
    main()
