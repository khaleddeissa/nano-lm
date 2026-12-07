"""Turning logits into the next token (docs/10)."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SamplingParams:
    max_new_tokens: int = 512
    temperature: float = 0.2          # 0 -> greedy. Low on purpose: a tiny model is most accurate near-greedy
    top_k: int = 40                   # 0 -> disabled
    top_p: float = 0.9                # 1.0 -> disabled
    repetition_penalty: float = 1.0   # >1 hurts exact copying (digits, names); loops are caught by the engine's loop guard
    thinking_budget: int | None = 768 # max tokens inside <think>...</think>; None = unlimited
    seed: int | None = None


def sample_token(logits: torch.Tensor, params: SamplingParams, generated: list[int],
                 banned_ids: torch.Tensor | None = None,
                 generator: torch.Generator | None = None) -> int:
    """logits: [vocab] (any float dtype)."""
    logits = logits.float().clone()
    if banned_ids is not None and banned_ids.numel():
        logits[banned_ids] = float("-inf")
    if params.repetition_penalty != 1.0 and generated:
        idx = torch.tensor(sorted(set(generated[-256:])), device=logits.device)
        vals = logits[idx]
        logits[idx] = torch.where(vals > 0, vals / params.repetition_penalty, vals * params.repetition_penalty)
    if params.temperature <= 0:
        return int(torch.argmax(logits))
    logits = logits / params.temperature
    if params.top_k and params.top_k < logits.numel():
        kth = torch.topk(logits, params.top_k).values[-1]
        logits[logits < kth] = float("-inf")
    probs = torch.softmax(logits, dim=-1)
    if params.top_p < 1.0:
        sorted_p, sorted_i = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_p, dim=-1)
        remove = cum - sorted_p > params.top_p   # keep the token that crosses the threshold
        sorted_p[remove] = 0.0
        probs = torch.zeros_like(probs).scatter(0, sorted_i, sorted_p)
        probs = probs / probs.sum()
    return int(torch.multinomial(probs, 1, generator=generator))
