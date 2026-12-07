"""Token generation engine: prefill, decode loop, prompt cache, thinking budget (docs/10, 11)."""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import torch

from ..model import KVCache, NanoLM, load_model
from ..tokenizer import NanoTokenizer
from .prompt_cache import PromptCache
from .sampling import SamplingParams, sample_token


class ContextLengthExceeded(ValueError):
    pass


def is_looping(tokens: list[int]) -> bool:
    """True if the tail of `tokens` is one short pattern repeated many times ("the the the the ...").

    Tiny models sometimes fall into such loops; stopping early beats printing 500 tokens of nonsense.
    """
    n = len(tokens)
    for p in range(1, 17):
        need = 8 if p < 3 else 4
        if n < p * need:
            continue
        tail = tokens[n - p * need:]
        if all(tail[i] == tail[i % p] for i in range(p * need)):
            return True
    return False


@dataclass
class GenerationStats:
    prompt_tokens: int = 0
    cached_tokens: int = 0        # prompt tokens served from the prompt cache
    completion_tokens: int = 0
    prefill_seconds: float = 0.0
    decode_seconds: float = 0.0
    finish_reason: str = ""       # "stop" | "length" | "repetition"
    thinking_truncated: bool = False


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class NanoEngine:
    PREFILL_CHUNK = 512
    MIN_ROOM = 16   # refuse to generate if fewer tokens than this remain in the window

    def __init__(self, model: NanoLM, tokenizer: NanoTokenizer, device: str | torch.device | None = None,
                 dtype: torch.dtype | None = None, prompt_cache: PromptCache | None = None,
                 use_prompt_cache: bool = True) -> None:
        self.device = torch.device(device) if device else default_device()
        if dtype is None:
            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.dtype = dtype
        self.model = model.to(device=self.device, dtype=dtype).eval()
        self.tokenizer = tokenizer
        self.prompt_cache = (prompt_cache or PromptCache()) if use_prompt_cache else None
        self._banned = torch.tensor([tokenizer.pad_id, *tokenizer.reserved_ids], device=self.device)
        self._nl = tokenizer.encode("\n")
        self._nn = tokenizer.encode("\n\n")

    @classmethod
    def from_checkpoint(cls, checkpoint: str | Path, tokenizer_path: str | Path, **kw) -> "NanoEngine":
        tok = NanoTokenizer.load(tokenizer_path)
        model = load_model(checkpoint)
        if model.cfg.vocab_size != tok.vocab_size:
            raise ValueError("Tokenizer and model vocab sizes differ")
        return cls(model, tok, **kw)

    @property
    def max_context(self) -> int:
        return self.model.cfg.max_seq_len

    @torch.inference_mode()
    def stream_tokens(self, prompt_ids: list[int], params: SamplingParams | None = None,
                      stats: GenerationStats | None = None) -> Iterator[int]:
        """Yield generated token ids one at a time (stop tokens are not yielded)."""
        params = params or SamplingParams()
        stats = stats if stats is not None else GenerationStats()
        tk = self.tokenizer
        ids = list(prompt_ids)
        if len(ids) >= self.max_context:
            raise ContextLengthExceeded(f"prompt has {len(ids)} tokens, context window is {self.max_context}")
        room = self.max_context - len(ids)
        if room < self.MIN_ROOM:
            raise ContextLengthExceeded(
                f"prompt has {len(ids)} tokens; only {room} left in the {self.max_context}-token window "
                f"(need >= {self.MIN_ROOM}). Shorten the conversation or offer fewer tools.")
        max_new = min(params.max_new_tokens, room)

        gen = None
        if params.seed is not None:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(params.seed)

        cache = KVCache(self.model.cfg, self.device, self.dtype)
        stats.prompt_tokens = len(ids)

        # ---- 1. prompt cache: reuse K/V for the longest known prefix --------------------
        n_cached = 0
        if self.prompt_cache is not None:
            entry, n = self.prompt_cache.lookup(ids)
            n = min(n, len(ids) - 1)          # always run >=1 token so we get fresh logits
            if entry is not None and n > 0:
                cache.restore(entry.k, entry.v, n)
                n_cached = n
        stats.cached_tokens = n_cached

        generated: list[int] = []
        try:
            # ---- 2. prefill the rest of the prompt, in chunks -----------------------------
            t0 = time.perf_counter()
            pending = ids[n_cached:]
            logits = None
            for i in range(0, len(pending), self.PREFILL_CHUNK):
                chunk = torch.tensor([pending[i:i + self.PREFILL_CHUNK]], device=self.device)
                logits, _ = self.model(chunk, kv_cache=cache, last_only=True)
            stats.prefill_seconds = time.perf_counter() - t0

            # ---- 3. decode loop -------------------------------------------------------------
            t1 = time.perf_counter()
            forced: deque[int] = deque()
            in_think, think_tokens = False, 0
            stats.finish_reason = "length"
            for _ in range(max_new):
                if forced:
                    tok = forced.popleft()
                else:
                    tok = sample_token(logits[0, -1], params, generated, self._banned, gen)
                if tok in (tk.im_end_id, tk.eos_id):
                    stats.finish_reason = "stop"
                    break
                generated.append(tok)
                stats.completion_tokens += 1
                yield tok
                if len(generated) >= 8 and is_looping(generated[-64:]):
                    stats.finish_reason = "repetition"
                    break

                if tok == tk.think_start_id:
                    in_think = True
                elif tok == tk.think_end_id:
                    in_think = False
                elif in_think:
                    think_tokens += 1
                    # Thinking budget: if the model rambles, close the think block for it.
                    if (params.thinking_budget is not None and think_tokens >= params.thinking_budget
                            and not forced):
                        forced.extend([*self._nl, tk.think_end_id, *self._nn])
                        stats.thinking_truncated = True
                logits, _ = self.model(torch.tensor([[tok]], device=self.device), kv_cache=cache, last_only=True)
            stats.decode_seconds = time.perf_counter() - t1
        finally:
            # ---- 4. remember what we computed so the next request can reuse it --------------
            if self.prompt_cache is not None and cache.length > 0:
                self.prompt_cache.store((ids + generated)[:cache.length], cache)

    def generate(self, prompt_ids: list[int], params: SamplingParams | None = None
                 ) -> tuple[list[int], GenerationStats]:
        """Non-streaming: run the same loop and return everything at once."""
        stats = GenerationStats()
        out = list(self.stream_tokens(prompt_ids, params, stats))
        return out, stats
