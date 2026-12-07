"""One training loop for both pre-training and SFT (docs/06, 07, 12)."""
from __future__ import annotations

import contextlib
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from ..model import NanoLM, load_weights, save_weights
from ..utils import set_seed, write_json
from .checkpoint import load_checkpoint, save_checkpoint, state_path
from .distributed import DistContext, all_reduce_mean, barrier, broadcast_flag
from .hub import HubSync
from .optim import build_optimizer, lr_at


class Batcher(Protocol):
    def get_train(self, step: int, j: int, rank: int): ...
    def num_eval_batches(self, cap: int = 20) -> int: ...
    def get_eval(self, k: int, rank: int): ...


@dataclass
class TrainConfig:
    stage: str                       # "pretrain" | "sft"
    output_dir: str
    total_steps: int
    warmup_steps: int
    lr: float
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    micro_batch: int = 4
    grad_accum: int = 8
    seq_len: int = 2048
    seed: int = 1337
    log_every: int = 10
    eval_every: int = 250
    save_every: int = 100
    hub_every: int = 500
    max_minutes: float | None = None
    max_session_steps: int | None = None
    hub_repo_id: str | None = None
    hub_private: bool = True
    grad_checkpoint: bool = False
    data_fingerprint: str = ""
    tokenizer_fingerprint: str = ""


def amp_setup(device: torch.device):
    """T4 (sm75) has no bf16 -> fp16 autocast + GradScaler. Ampere+ uses bf16 and needs no scaler."""
    if device.type != "cuda":
        return None, None
    if torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.bfloat16, None
    try:
        scaler = torch.amp.GradScaler("cuda")
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler()
    return torch.float16, scaler


class Trainer:
    def __init__(self, model: NanoLM, batcher: Batcher, cfg: TrainConfig, ctx: DistContext) -> None:
        self.cfg, self.ctx, self.batcher = cfg, ctx, batcher
        self.raw = model.to(ctx.device)
        self.raw.gradient_checkpointing = cfg.grad_checkpoint
        self.amp_dtype, self.scaler = amp_setup(ctx.device)
        self.optimizer = build_optimizer(self.raw, cfg.lr, cfg.weight_decay, cfg.betas)
        self.model = DDP(self.raw, device_ids=[ctx.local_rank] if ctx.device.type == "cuda" else None) \
            if ctx.distributed else self.raw
        self.out = Path(cfg.output_dir)
        self.hub = HubSync(cfg.hub_repo_id, cfg.hub_private) if (cfg.hub_repo_id and ctx.is_main) else None

    # ------------------------------------------------------------------ helpers
    def signature(self) -> dict:
        c = self.cfg
        sig = {"stage": c.stage, "world_size": self.ctx.world_size, "seq_len": c.seq_len, "seed": c.seed,
               "global_batch": c.micro_batch * self.ctx.world_size * c.grad_accum,
               "total_steps": c.total_steps, "warmup_steps": c.warmup_steps, "lr": c.lr,
               "data_fingerprint": c.data_fingerprint, "tokenizer_fingerprint": c.tokenizer_fingerprint}
        if c.stage == "sft":
            sig["micro_batch"] = c.micro_batch  # SFT batch composition depends on it
        return sig

    def _autocast(self):
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type=self.ctx.device.type, dtype=self.amp_dtype)

    def _move(self, batch):
        return tuple(t.to(self.ctx.device, non_blocking=True) for t in batch)

    @torch.no_grad()
    def evaluate(self) -> float | None:
        n = self.batcher.num_eval_batches()
        if n == 0:
            return None
        self.model.eval()
        total = 0.0
        for k in range(n):
            x, y = self._move(self.batcher.get_eval(k, self.ctx.rank))
            with self._autocast():
                _, loss = self.model(x, labels=y)
            total += loss.item()
        self.model.train()
        return all_reduce_mean(total / n, self.ctx)

    def _save(self, step: int, upload: bool, final: bool = False) -> None:
        if not self.ctx.is_main:
            return
        if self.hub is not None:
            self.hub.wait()  # never overwrite files that are still being uploaded
        weights = self.out / "latest.safetensors"
        meta = {"stage": self.cfg.stage, "tokenizer_fingerprint": self.cfg.tokenizer_fingerprint}
        save_checkpoint(self.raw, self.optimizer, self.scaler, step, self.signature(), weights, meta)
        extra = {}
        if final:  # always export a small fp16 copy for inference
            fp16 = self.out / "model_fp16.safetensors"
            save_weights(self.raw, fp16, {"step": step, **meta}, dtype=torch.float16)
            extra["model_fp16.safetensors"] = fp16
        if self.hub is not None and upload:
            self.hub.upload_checkpoint(self.cfg.stage, weights, state_path(weights), self.raw.cfg.to_dict(),
                                       f"{self.cfg.stage} step {step}", extra, background=not final)
            if final:
                self.hub.wait()
        print(f"[ckpt] saved step {step}" + (" and uploaded" if self.hub is not None and upload else ""), flush=True)

    # ------------------------------------------------------------------ main loop
    def fit(self, resume: str | None = None, init_from: str | None = None) -> dict:
        c, ctx = self.cfg, self.ctx
        set_seed(c.seed + ctx.rank)
        self.out.mkdir(parents=True, exist_ok=True)
        step = 0
        if resume:
            step = load_checkpoint(resume, self.raw, self.optimizer, self.scaler, self.signature())
            print(f"[resume] continuing from step {step}", flush=True)
        elif init_from:
            load_weights(self.raw, init_from)
            print(f"[init] loaded weights from {init_from}", flush=True)
        if self.hub is not None and ctx.is_main:
            self.hub.ensure_card()

        tokens_per_step = c.micro_batch * ctx.world_size * c.grad_accum * c.seq_len
        min_lr = c.lr * c.min_lr_ratio
        t_session, session_steps, last_loss = time.time(), 0, float("nan")
        completed = step >= c.total_steps   # resuming an already-finished run must still report success
        self.model.train()
        print(f"[train] {c.stage}: steps {step}->{c.total_steps}, global batch "
              f"{c.micro_batch * ctx.world_size * c.grad_accum} seqs, {tokens_per_step:,} tok/step, "
              f"amp={self.amp_dtype}, world={ctx.world_size}", flush=True)

        while step < c.total_steps:
            t0 = time.time()
            lr = lr_at(step, c.warmup_steps, c.total_steps, c.lr, min_lr)
            for g in self.optimizer.param_groups:
                g["lr"] = lr
            self.optimizer.zero_grad(set_to_none=True)
            loss_sum = torch.zeros((), device=ctx.device)
            step_tokens = 0
            for j in range(c.grad_accum):
                x, y = self._move(self.batcher.get_train(step, j, ctx.rank))
                step_tokens += x.numel() * ctx.world_size
                last_micro = j == c.grad_accum - 1
                sync = contextlib.nullcontext() if (last_micro or not ctx.distributed) else self.model.no_sync()
                with sync:
                    with self._autocast():
                        _, loss = self.model(x, labels=y)
                    scaled = loss / c.grad_accum
                    (self.scaler.scale(scaled) if self.scaler else scaled).backward()
                loss_sum += loss.detach() / c.grad_accum
            if self.scaler:
                self.scaler.unscale_(self.optimizer)
            gnorm = torch.nn.utils.clip_grad_norm_(self.raw.parameters(), c.grad_clip)
            if self.scaler:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            step += 1
            session_steps += 1

            if step % c.log_every == 0 or step == c.total_steps:
                last_loss = all_reduce_mean(loss_sum.item(), ctx)
                dt = time.time() - t0
                if ctx.is_main:
                    print(f"step {step}/{c.total_steps} | loss={last_loss:.4f} | tok/s={step_tokens / dt:.0f} "
                          f"| lr={lr:.2e} | gnorm={float(gnorm):.2f}", flush=True)
            if c.eval_every and step % c.eval_every == 0:
                val = self.evaluate()
                if val is not None and ctx.is_main:
                    print(f"[eval] step {step} | val_loss={val:.4f}", flush=True)

            done = step >= c.total_steps
            stop = False
            if ctx.is_main:
                stop = bool((c.max_minutes and (time.time() - t_session) / 60 >= c.max_minutes)
                            or (c.max_session_steps and session_steps >= c.max_session_steps))
            stop = broadcast_flag(stop, ctx)
            if done or stop:
                completed = done
                self._save(step, upload=True, final=done)
                break
            if c.save_every and step % c.save_every == 0:
                self._save(step, upload=bool(c.hub_every and step % c.hub_every == 0))

        barrier(ctx)
        summary = {"stage": c.stage, "step": step, "total_steps": c.total_steps, "completed": completed,
                   "last_loss": last_loss, "config": asdict(c)}
        if ctx.is_main:
            write_json(self.out / "run_summary.json", summary)
            print(f"[done] {'training complete' if completed else 'session saved (resume to continue)'} at step {step}",
                  flush=True)
        return summary
