"""Rotary position embeddings (RoPE), docs/02."""
from __future__ import annotations

import torch


class RotaryEmbedding:
    """Lazily builds cos/sin tables.

    Deliberately *not* an nn.Module: ``model.half()`` would otherwise cast the
    tables to fp16 and silently lose precision at long positions.
    """

    def __init__(self, head_dim: int, max_seq_len: int, theta: float) -> None:
        self.head_dim, self.max_seq_len, self.theta = head_dim, max_seq_len, theta
        self._cos: torch.Tensor | None = None
        self._sin: torch.Tensor | None = None

    def _build(self, device: torch.device) -> None:
        inv_freq = 1.0 / (
            self.theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device) / self.head_dim)
        )
        t = torch.arange(self.max_seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)  # [max_seq_len, head_dim/2]
        self._cos, self._sin = freqs.cos(), freqs.sin()

    def get(self, start: int, length: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        end = start + length
        if end > self.max_seq_len:
            raise ValueError(f"Position {end} exceeds max_seq_len={self.max_seq_len}")
        if self._cos is None or self._cos.device != device:
            self._build(device)
        return self._cos[start:end], self._sin[start:end]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate pairs (x[i], x[i+d/2]) by a position-dependent angle.

    x: [B, H, T, head_dim]; cos/sin: [T, head_dim/2].
    """
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    cos, sin = cos[None, None], sin[None, None]
    out = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
    return out.to(x.dtype)
