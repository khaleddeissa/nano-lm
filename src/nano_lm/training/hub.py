"""Hugging Face Hub sync: upload checkpoints while training, download them to resume (docs/12)."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

MODEL_CARD = """---
license: mit
library_name: nano-lm
tags: [education, small-llm, tool-calling, reasoning]
---
# {repo}

Trained with [nano-lm](https://github.com/Khaledayman9/nano-lm): a tiny, readable LLM that mimics modern
(Llama/Qwen-style) architectures — GQA, RoPE, RMSNorm, SwiGLU, QK-norm — with thinking, tool calling,
streaming and prompt caching. Trained on 2x NVIDIA T4 (Kaggle). **Educational model: expect mistakes.**

Layout: `pretrain/` and `sft/` each hold `model.safetensors` (fp32, resumable), `training_state.pt`,
`config.json` and (when finished) `model_fp16.safetensors`. `tokenizer.json` is at the repo root.
"""


def _token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")


class HubSync:
    def __init__(self, repo_id: str, private: bool = True) -> None:
        self.repo_id = repo_id
        self.api = HfApi(token=_token())
        self.api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
        self._pending = []

    def wait(self) -> None:
        """Block until background uploads finish (call before overwriting local files)."""
        for fut in self._pending:
            fut.result()
        self._pending = []

    def upload_file_once(self, local: str | Path, remote: str) -> None:
        self.api.upload_file(path_or_fileobj=str(local), path_in_repo=remote, repo_id=self.repo_id)

    def ensure_card(self) -> None:
        try:
            hf_hub_download(self.repo_id, "README.md", token=_token())
        except Exception:
            self.api.upload_file(path_or_fileobj=MODEL_CARD.format(repo=self.repo_id).encode(),
                                 path_in_repo="README.md", repo_id=self.repo_id)

    def upload_checkpoint(self, stage: str, weights: Path, training_state: Path | None, config: dict,
                          message: str, extra: dict[str, Path] | None = None, background: bool = True) -> None:
        self.wait()
        ops = [CommitOperationAdd(f"{stage}/model.safetensors", str(weights)),
               CommitOperationAdd(f"{stage}/config.json", json.dumps(config, indent=2).encode())]
        if training_state is not None:
            ops.append(CommitOperationAdd(f"{stage}/training_state.pt", str(training_state)))
        for remote, local in (extra or {}).items():
            ops.append(CommitOperationAdd(f"{stage}/{remote}", str(local)))
        fut = self.api.create_commit(repo_id=self.repo_id, operations=ops, commit_message=message,
                                     run_as_future=background)
        if background:
            self._pending.append(fut)


def download_stage(repo_id: str, stage: str, out_dir: str | Path = "artifacts", training_state: bool = False,
                   fp16: bool = False) -> Path:
    """Download `<stage>/model.safetensors` (+ optimizer state) and the tokenizer. Returns the weights path."""
    out = Path(out_dir)
    tok = hf_hub_download(repo_id, "tokenizer.json", local_dir=str(out), token=_token())
    name = "model_fp16.safetensors" if fp16 else "model.safetensors"
    weights = Path(hf_hub_download(repo_id, f"{stage}/{name}", local_dir=str(out), token=_token()))
    hf_hub_download(repo_id, f"{stage}/config.json", local_dir=str(out), token=_token())
    if training_state:
        st = Path(hf_hub_download(repo_id, f"{stage}/training_state.pt", local_dir=str(out), token=_token()))
        shutil.copy2(st, weights.with_suffix(".training.pt"))
    return weights
