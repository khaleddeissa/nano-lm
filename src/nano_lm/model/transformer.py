"""The full decoder-only language model (docs/05)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..config import ModelConfig
from .block import TransformerBlock
from .kv_cache import KVCache
from .norm import RMSNorm
from .rope import RotaryEmbedding


class NanoLM(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.gradient_checkpointing = False
        self.apply(self._init_weights)
        # GPT-2/Llama trick: shrink the init of layers that write into the residual
        # stream so activations don't grow with depth.
        scale = cfg.init_std / math.sqrt(2 * cfg.n_layers)
        for layer in self.layers:
            nn.init.normal_(layer.attn.wo.weight, mean=0.0, std=scale)
            nn.init.normal_(layer.mlp.w_down.weight, mean=0.0, std=scale)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.init_std)

    def num_parameters(self, exclude_embeddings: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())  # tied weights are counted once
        if exclude_embeddings:
            n -= self.tok_emb.weight.numel()
        return n

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None,
                kv_cache: KVCache | None = None, last_only: bool = False
                ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Returns (logits, loss).

        * training: pass ``labels`` (same shape as input_ids, -100 = ignore). Returns (None, loss).
        * inference: pass ``kv_cache``; ``last_only=True`` returns logits for the last position only.
        """
        B, T = input_ids.shape
        start = kv_cache.length if kv_cache is not None else 0
        x = self.tok_emb(input_ids)
        cos, sin = self.rope.get(start, T, input_ids.device)

        for i, layer in enumerate(self.layers):
            if self.gradient_checkpointing and self.training and kv_cache is None:
                x = checkpoint(layer, x, cos, sin, use_reentrant=False)
            else:
                x = layer(x, cos, sin, kv_cache, i)
        x = self.norm(x)
        if kv_cache is not None:
            kv_cache.advance(T)

        if labels is not None:
            logits = self.lm_head(x[:, :-1]).float()          # position t predicts token t+1
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   labels[:, 1:].reshape(-1), ignore_index=-100)
            return None, loss
        if last_only:
            x = x[:, -1:]
        return self.lm_head(x), None
