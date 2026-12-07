"""Checkpoint = weights (.safetensors) + training state (.training.pt) with an integrity link."""
from __future__ import annotations

import os
from pathlib import Path

import torch

from ..model import NanoLM, load_weights, read_metadata, save_weights
from ..utils import file_digest


def state_path(weights: str | Path) -> Path:
    return Path(weights).with_suffix(".training.pt")


def save_checkpoint(model: NanoLM, optimizer, scaler, step: int, signature: dict, path: str | Path,
                    metadata: dict | None = None) -> Path:
    path = Path(path)
    meta = {"step": step, **(metadata or {})}
    save_weights(model, path, meta)
    state = {
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "global_step": step,
        "signature": signature,
        "checkpoint_sha256": file_digest(path),   # binds this state to exactly these weights
    }
    sp = state_path(path)
    tmp = sp.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, sp)
    return path


def load_checkpoint(path: str | Path, model: NanoLM, optimizer, scaler, signature: dict) -> int:
    """Restore weights + optimizer + scaler; refuse if the run configuration changed."""
    path = Path(path)
    state = torch.load(state_path(path), map_location="cpu", weights_only=True)
    if state["checkpoint_sha256"] != file_digest(path):
        raise RuntimeError("Weights and training state do not belong together")
    bad = {k: (state["signature"].get(k), v) for k, v in signature.items() if state["signature"].get(k) != v}
    if bad:
        raise RuntimeError(f"Run configuration differs from the checkpoint (saved, now): {bad}")
    load_weights(model, path)
    optimizer.load_state_dict(state["optimizer"])
    if scaler is not None and state["scaler"] is not None:
        scaler.load_state_dict(state["scaler"])
    return int(state["global_step"])


def checkpoint_step(path: str | Path) -> int:
    return int(read_metadata(path).get("step", -1))
