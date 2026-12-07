"""On-disk token formats: flat uint16 pre-training bins and indexed SFT bins."""
from __future__ import annotations

from pathlib import Path

import numpy as np

DTYPE = np.uint16  # vocab must be < 65536


class TokenBinWriter:
    """Append-only flat token file for pre-training (documents separated by <|endoftext|>)."""

    def __init__(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "wb")
        self.n = 0

    def write(self, ids: list[int]) -> None:
        np.asarray(ids, dtype=DTYPE).tofile(self.f)
        self.n += len(ids)

    def close(self) -> None:
        self.f.close()


class SFTWriter:
    """Writes variable-length samples: tokens.bin (uint16), mask.bin (uint8), offsets.npy."""

    def __init__(self, out_dir: str | Path) -> None:
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tok_f = open(self.dir / "tokens.bin", "wb")
        self.mask_f = open(self.dir / "mask.bin", "wb")
        self.offsets = [0]

    def add(self, ids: list[int], mask: list[int]) -> None:
        np.asarray(ids, dtype=DTYPE).tofile(self.tok_f)
        np.asarray(mask, dtype=np.uint8).tofile(self.mask_f)
        self.offsets.append(self.offsets[-1] + len(ids))

    def close(self) -> None:
        self.tok_f.close(); self.mask_f.close()
        np.save(self.dir / "offsets.npy", np.asarray(self.offsets, dtype=np.int64))


class SFTDataset:
    def __init__(self, directory: str | Path) -> None:
        d = Path(directory)
        self.tokens = np.memmap(d / "tokens.bin", dtype=DTYPE, mode="r")
        self.mask = np.memmap(d / "mask.bin", dtype=np.uint8, mode="r")
        self.offsets = np.load(d / "offsets.npy")
        self.lengths = np.diff(self.offsets)

    def __len__(self) -> int:
        return len(self.lengths)

    def get(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = self.offsets[i], self.offsets[i + 1]
        return self.tokens[a:b], self.mask[a:b]
