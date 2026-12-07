"""Deterministic batch builders. `batch = f(step, micro_step, rank)` -- so resuming a run
needs no data-loader state, only the step number (docs/06)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .packed import DTYPE, SFTDataset

Batch = tuple[torch.Tensor, torch.Tensor]  # (input_ids, labels)


class PretrainBatcher:
    """Non-overlapping seq_len chunks of one long token stream, reshuffled every epoch."""

    def __init__(self, train_bin: str | Path, val_bin: str | Path | None, seq_len: int,
                 micro_batch: int, world_size: int, grad_accum: int, seed: int = 1337) -> None:
        self.T, self.mb, self.world, self.accum, self.seed = seq_len, micro_batch, world_size, grad_accum, seed
        self.train = np.memmap(train_bin, dtype=DTYPE, mode="r")
        self.n_seq = len(self.train) // seq_len
        self.val = np.memmap(val_bin, dtype=DTYPE, mode="r") if val_bin and Path(val_bin).exists() else None
        self.global_batch = micro_batch * world_size * grad_accum
        if self.n_seq < self.global_batch:
            raise ValueError(f"Only {self.n_seq} sequences but a global batch needs {self.global_batch}")
        self.steps_per_epoch = self.n_seq // self.global_batch
        self._perm_epoch, self._perm = -1, None

    def _permutation(self, epoch: int) -> np.ndarray:
        if epoch != self._perm_epoch:
            self._perm = np.random.default_rng(self.seed + epoch).permutation(self.n_seq)
            self._perm_epoch = epoch
        return self._perm

    def _tensor(self, rows: list[np.ndarray]) -> Batch:
        x = torch.from_numpy(np.stack(rows).astype(np.int64))
        return x, x

    def get_train(self, step: int, j: int, rank: int) -> Batch:
        epoch, i = divmod(step, self.steps_per_epoch)
        perm = self._permutation(epoch)
        base = i * self.global_batch + (j * self.world + rank) * self.mb
        rows = [self.train[perm[base + k] * self.T:(perm[base + k] + 1) * self.T] for k in range(self.mb)]
        return self._tensor(rows)

    def num_eval_batches(self, cap: int = 20) -> int:
        if self.val is None:
            return 0
        return min(cap, (len(self.val) // self.T) // (self.mb * self.world))

    def get_eval(self, k: int, rank: int) -> Batch:
        base = (k * self.world + rank) * self.mb
        return self._tensor([self.val[(base + i) * self.T:(base + i + 1) * self.T] for i in range(self.mb)])


class SFTBatcher:
    """Length-grouped, padded batches with loss masks (assistant tokens only)."""

    def __init__(self, train: SFTDataset, eval_ds: SFTDataset | None, seq_len: int, micro_batch: int,
                 world_size: int, grad_accum: int, pad_id: int, seed: int = 1337) -> None:
        self.ds, self.eval_ds, self.T = train, eval_ds, seq_len
        self.mb, self.world, self.accum, self.pad, self.seed = micro_batch, world_size, grad_accum, pad_id, seed
        self.batches_per_epoch = len(train) // micro_batch
        self.steps_per_epoch = self.batches_per_epoch // (world_size * grad_accum)
        if self.steps_per_epoch < 1:
            raise ValueError("Dataset too small for one optimizer step")
        self._cache_epoch, self._cache = -1, None

    def _epoch_batches(self, epoch: int) -> list[np.ndarray]:
        if epoch != self._cache_epoch:
            rng = np.random.default_rng(self.seed + epoch)
            perm = rng.permutation(len(self.ds))
            mega = self.mb * 50                       # sort by length inside windows -> little padding
            batches = []
            for s in range(0, len(perm) - self.mb + 1, mega):
                chunk = perm[s:s + mega]
                chunk = chunk[np.argsort(self.ds.lengths[chunk], kind="stable")]
                batches += [chunk[i:i + self.mb] for i in range(0, len(chunk) - self.mb + 1, self.mb)]
            order = rng.permutation(len(batches))
            self._cache, self._cache_epoch = [batches[i] for i in order], epoch
        return self._cache

    def _collate(self, ds: SFTDataset, idxs: np.ndarray) -> Batch:
        items = [ds.get(int(i)) for i in idxs]
        L = min(self.T, max(len(t) for t, _ in items))
        L = (L + 7) // 8 * 8
        ids = np.full((len(items), L), self.pad, dtype=np.int64)
        lab = np.full((len(items), L), -100, dtype=np.int64)
        for r, (t, m) in enumerate(items):
            n = min(len(t), L)
            tt = t[:n].astype(np.int64)          # memmap is uint16: cast before mixing with -100
            ids[r, :n] = tt
            lab[r, :n] = np.where(m[:n] == 1, tt, -100)
        return torch.from_numpy(ids), torch.from_numpy(lab)

    def get_train(self, step: int, j: int, rank: int) -> Batch:
        epoch, i = divmod(step, self.steps_per_epoch)
        batches = self._epoch_batches(epoch)
        return self._collate(self.ds, batches[(i * self.accum + j) * self.world + rank])

    def num_eval_batches(self, cap: int = 20) -> int:
        if self.eval_ds is None:
            return 0
        return min(cap, len(self.eval_ds) // (self.mb * self.world))

    def get_eval(self, k: int, rank: int) -> Batch:
        base = (k * self.world + rank) * self.mb
        return self._collate(self.eval_ds, np.arange(base, base + self.mb))
