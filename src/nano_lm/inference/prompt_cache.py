"""Prompt (prefix) caching: reuse the KV cache of a previously seen prompt prefix (docs/11)."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ..model.kv_cache import KVCache


def common_prefix_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


@dataclass
class CacheEntry:
    tokens: list[int]
    k: torch.Tensor
    v: torch.Tensor
    tick: int = 0


@dataclass
class CacheStats:
    lookups: int = 0
    hits: int = 0
    tokens_reused: int = 0


class PromptCache:
    """LRU store of (token ids -> KV tensors).

    Because attention is causal, the K/V of position i only depend on tokens 0..i.
    So for a new prompt we can reuse the K/V of *any* stored sequence for the
    longest common prefix and only run the model on the remaining tokens.
    This is the same idea as Anthropic's prompt caching / vLLM prefix caching.
    """

    def __init__(self, max_entries: int = 8, min_prefix: int = 8) -> None:
        self.max_entries, self.min_prefix = max_entries, min_prefix
        self.entries: list[CacheEntry] = []
        self.stats = CacheStats()
        self._tick = 0

    def lookup(self, tokens: list[int]) -> tuple[CacheEntry | None, int]:
        self.stats.lookups += 1
        best, best_n = None, 0
        for e in self.entries:
            n = common_prefix_len(e.tokens, tokens)
            if n > best_n:
                best, best_n = e, n
        if best is None or best_n < self.min_prefix:
            return None, 0
        self._tick += 1
        best.tick = self._tick
        self.stats.hits += 1
        self.stats.tokens_reused += best_n
        return best, best_n

    def store(self, tokens: list[int], cache: KVCache) -> None:
        """Save the first ``cache.length`` positions (tokens must be the ids that produced them)."""
        n = min(cache.length, len(tokens))
        if n < self.min_prefix:
            return
        tokens = tokens[:n]
        # An existing entry that is a prefix of the new one is redundant: replace it.
        self.entries = [e for e in self.entries if common_prefix_len(e.tokens, tokens) < len(e.tokens)]
        k, v = cache.snapshot(n)
        self._tick += 1
        self.entries.append(CacheEntry(tokens, k, v, self._tick))
        while len(self.entries) > self.max_entries:
            self.entries.remove(min(self.entries, key=lambda e: e.tick))

    def clear(self) -> None:
        self.entries.clear()
