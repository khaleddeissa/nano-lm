"""One pre-norm transformer block: x + Attn(Norm(x)); x + MLP(Norm(x))."""
import torch
from torch import nn

from ..config import ModelConfig
from .attention import Attention
from .kv_cache import KVCache
from .mlp import SwiGLU
from .norm import RMSNorm


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                cache: KVCache | None = None, layer_idx: int = 0) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin, cache, layer_idx)
        x = x + self.mlp(self.ffn_norm(x))
        return x
