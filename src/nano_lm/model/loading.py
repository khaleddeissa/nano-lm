"""Saving / loading weights as safetensors with the config stored in the file metadata."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import save_file

from ..config import ModelConfig
from .transformer import NanoLM


def save_weights(model: nn.Module | NanoLM, path: str | Path, metadata: dict | None = None,
                 dtype: torch.dtype | None = None) -> Path:
    """Write weights atomically. Tied lm_head is skipped (it is the embedding)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {}
    for k, v in model.state_dict().items():
        if model.cfg.tie_embeddings and k == "lm_head.weight":
            continue
        t = v.detach().cpu().contiguous()
        state[k] = t.to(dtype) if dtype is not None and t.is_floating_point() else t
    meta = {"config": json.dumps(model.cfg.to_dict())}
    meta.update({k: str(v) for k, v in (metadata or {}).items()})
    tmp = path.with_suffix(path.suffix + ".tmp")
    save_file(state, str(tmp), metadata=meta)
    tmp.replace(path)
    return path


def read_metadata(path: str | Path) -> dict:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return dict(f.metadata() or {})


def load_weights(model: NanoLM, path: str | Path) -> None:
    state = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for k in f.keys():
            state[k] = f.get_tensor(k)
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed = {"lm_head.weight"} if model.cfg.tie_embeddings else set()
    if unexpected or set(missing) - allowed:
        raise RuntimeError(f"Bad checkpoint. missing={missing} unexpected={unexpected}")


def load_model(path: str | Path, device: str | torch.device = "cpu",
               dtype: torch.dtype = torch.float32) -> NanoLM:
    """Rebuild the architecture from the file's own metadata, then load the weights."""
    meta = read_metadata(path)
    cfg = ModelConfig.from_dict(json.loads(meta["config"]))
    model = NanoLM(cfg)
    load_weights(model, path)
    return model.to(device=device, dtype=dtype).eval()
