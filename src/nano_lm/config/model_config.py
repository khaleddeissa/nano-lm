"""Model hyper-parameters and size presets.

Everything that defines the *shape* of the network lives in one dataclass so a
checkpoint can be rebuilt from its own metadata (see docs/05_transformer_block_and_model.md).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any


@dataclass
class ModelConfig:
    name: str = "nano-100m"
    vocab_size: int = 32000
    max_seq_len: int = 2048        # the (small) context window
    dim: int = 768                 # residual stream width ("d_model")
    n_layers: int = 12
    n_heads: int = 12              # query heads
    n_kv_heads: int = 4            # key/value heads (GQA: n_heads % n_kv_heads == 0)
    ffn_dim: int = 2048            # SwiGLU hidden width
    head_dim: int = 0              # 0 -> dim // n_heads
    rope_theta: float = 500_000.0  # RoPE base frequency (Llama-3 value)
    norm_eps: float = 1e-5
    qk_norm: bool = True           # RMSNorm on q and k per head (Qwen3 / Gemma style)
    tie_embeddings: bool = True    # share input embedding and output projection
    init_std: float = 0.02

    def __post_init__(self) -> None:
        if self.head_dim == 0:
            self.head_dim = self.dim // self.n_heads
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be a multiple of n_kv_heads")
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for rotary embeddings")

    @property
    def n_rep(self) -> int:
        """How many query heads share one key/value head."""
        return self.n_heads // self.n_kv_heads

    def num_params(self, include_embeddings: bool = True) -> int:
        """Analytic parameter count (matches sum(p.numel()) of the real model)."""
        q = self.dim * self.n_heads * self.head_dim
        kv = 2 * self.dim * self.n_kv_heads * self.head_dim
        o = self.n_heads * self.head_dim * self.dim
        attn = q + kv + o + (2 * self.head_dim if self.qk_norm else 0)
        mlp = 3 * self.dim * self.ffn_dim
        per_layer = attn + mlp + 2 * self.dim
        total = self.n_layers * per_layer + self.dim  # + final norm
        emb = self.vocab_size * self.dim
        if include_embeddings:
            total += emb
            if not self.tie_embeddings:
                total += emb
        return total

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelConfig":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def with_overrides(self, **kw: Any) -> "ModelConfig":
        kw = {k: v for k, v in kw.items() if v is not None}
        return replace(self, **kw)


PRESETS: dict[str, ModelConfig] = {
    # ~5M. Runs on a laptop CPU; used by the unit tests and quick smoke runs.
    "nano-tiny": ModelConfig(name="nano-tiny", dim=128, n_layers=4, n_heads=4,
                             n_kv_heads=2, ffn_dim=352, max_seq_len=512),
    # ~2.5M. Trainable from scratch on a laptop CPU in about an hour: proves the recipe end to end.
    "nano-mini": ModelConfig(name="nano-mini", dim=192, n_layers=5, n_heads=6, n_kv_heads=2,
                             ffn_dim=512, max_seq_len=1024),
    # ~100M. The size the Kaggle 2xT4 notebook actually trains.
    "nano-100m": ModelConfig(name="nano-100m", dim=768, n_layers=12, n_heads=12,
                             n_kv_heads=4, ffn_dim=2048),
    # ~1B (Llama-3.2-1B shaped, but with our 32k vocab). Architecture study / bigger hardware.
    "nano-1b": ModelConfig(name="nano-1b", dim=2048, n_layers=16, n_heads=32,
                           n_kv_heads=8, ffn_dim=8192),
    # ~2B. Same story as nano-1b, one step up.
    "nano-2b": ModelConfig(name="nano-2b", dim=2560, n_layers=28, n_heads=20,
                           n_kv_heads=4, ffn_dim=6912, head_dim=128),
}


def get_config(name: str = "nano-100m", **overrides: Any) -> ModelConfig:
    if name not in PRESETS:
        raise KeyError(f"Unknown model preset '{name}'. Choose from {sorted(PRESETS)}")
    return PRESETS[name].with_overrides(**overrides)
