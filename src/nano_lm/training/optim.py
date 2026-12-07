"""AdamW with decoupled weight decay on matrices only, and warmup + cosine LR (docs/06)."""
from __future__ import annotations

import math

import torch

from ..model import NanoLM


def build_optimizer(model: NanoLM, lr: float, weight_decay: float, betas=(0.9, 0.95)) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # decay only 2-D weight matrices; never norms or the embedding table
        (decay if p.ndim >= 2 and "tok_emb" not in name else no_decay).append(p)
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    fused = torch.cuda.is_available() and next(model.parameters()).is_cuda
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=1e-8, fused=fused or None)


def lr_at(step: int, warmup: int, total: int, max_lr: float, min_lr: float) -> float:
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= total:
        return min_lr
    progress = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))
