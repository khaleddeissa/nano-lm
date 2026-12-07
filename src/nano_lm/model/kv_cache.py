"""Pre-allocated key/value cache for incremental decoding (docs/11)."""
from __future__ import annotations

import torch

from ..config import ModelConfig


class KVCache:
    """Stores K and V of every layer for one sequence (batch size 1 by default).

    ``length`` is the number of positions whose K/V are already stored. The model
    calls ``update`` once per layer during a forward pass and ``advance`` once at the end.
    """

    def __init__(self, cfg: ModelConfig, device: torch.device | str = "cpu",
                 dtype: torch.dtype = torch.float32, batch_size: int = 1,
                 max_len: int | None = None) -> None:
        self.max_len = max_len or cfg.max_seq_len
        shape = (cfg.n_layers, batch_size, cfg.n_kv_heads, self.max_len, cfg.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.length = 0

    def update(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = k.shape[2]
        s = self.length
        if s + t > self.max_len:
            raise ValueError("KV cache is full")
        self.k[layer_idx, :, :, s:s + t] = k
        self.v[layer_idx, :, :, s:s + t] = v
        return self.k[layer_idx, :, :, :s + t], self.v[layer_idx, :, :, :s + t]

    def advance(self, n: int) -> None:
        self.length += n

    def crop(self, n: int) -> None:
        """Forget everything after position n (valid because attention is causal)."""
        self.length = min(self.length, n)

    def snapshot(self, n: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.length if n is None else n
        return self.k[:, :, :, :n].clone(), self.v[:, :, :, :n].clone()

    def restore(self, k: torch.Tensor, v: torch.Tensor, n: int) -> None:
        """Load the first n positions from a snapshot (used by the prompt cache)."""
        self.k[:, :, :, :n] = k[:, :, :, :n]
        self.v[:, :, :, :n] = v[:, :, :, :n]
        self.length = n

    def reset(self) -> None:
        self.length = 0
