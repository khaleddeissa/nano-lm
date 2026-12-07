"""Hugging Face dataset loaders (docs/13). Imported lazily so the package works without `datasets`."""
from __future__ import annotations

import random
import re
from typing import Iterator

from ..chat import Message
from .records import Conversation

# -------------------------------------------------------------- pre-training text
PRETRAIN_SOURCES: dict[str, dict] = {
    # Educational web pages, quality-filtered by a classifier (score >= 3), deduplicated.
    "fineweb_edu": dict(path="HuggingFaceTB/smollm-corpus", name="fineweb-edu-dedup", weight=0.60),
    # Synthetic textbooks, stories and how-tos written by a big LLM: very clean, "explains things".
    "cosmopedia_v2": dict(path="HuggingFaceTB/smollm-corpus", name="cosmopedia-v2", weight=0.30),
    # Math pages with step-by-step solutions: the seed of arithmetic / reasoning ability.
    "finemath": dict(path="HuggingFaceTB/finemath", name="finemath-4plus", weight=0.10),
}


def iter_text(path: str, name: str | None, seed: int = 0, buffer_size: int = 10_000,
              text_field: str = "text") -> Iterator[str]:
    from datasets import load_dataset
    ds = load_dataset(path, name, split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=buffer_size)
    for ex in ds:
        t = ex.get(text_field)
        if t and len(t) > 200:
            yield t


def mixed_text_stream(sources: dict[str, dict] | None = None, seed: int = 0) -> Iterator[tuple[str, str]]:
    """Randomly interleave sources by weight. Yields (source_name, text). Drops a source that fails."""
    sources = sources or PRETRAIN_SOURCES
    rng = random.Random(seed)
    iters: dict[str, Iterator[str]] = {}
    for k, s in sources.items():
        iters[k] = iter_text(s["path"], s["name"], seed=seed)
    weights = {k: sources[k]["weight"] for k in iters}
    while iters:
        k = rng.choices(list(weights), [weights[x] for x in weights])[0]
        try:
            yield k, next(iters[k])
        except StopIteration:
            iters.pop(k); weights.pop(k)
        except Exception as e:  # network / gated / renamed dataset
            print(f"[warn] source '{k}' failed ({type(e).__name__}: {e}); dropping it")
            iters.pop(k); weights.pop(k)


# -------------------------------------------------------------- SFT conversations
SMOLTALK_DEFAULT_LIMITS = {
    "everyday-conversations": 2400, "smol-constraints": 8000, "smol-rewrite": 8000,
    "smol-summarize": 8000, "smol-magpie-ultra": 40000, "systemchats-30k": 10000, "openhermes-100k": 15000,
}
_BAD_MARKERS = ("<|im_", "<think>", "</think>", "<tool_call>", "<|endoftext|>", "<|pad|>")


def _clean(msgs: list[dict]) -> list[Message] | None:
    """Keep only well-formed [system?] user/assistant alternating chats that end with the assistant."""
    out: list[Message] = []
    for m in msgs:
        role, text = m.get("role"), (m.get("content") or "").strip()
        if role not in ("system", "user", "assistant") or not text or any(b in text for b in _BAD_MARKERS):
            return None
        out.append(Message(role, text))
    body = out[1:] if out and out[0].role == "system" else out
    if len(body) < 2 or body[-1].role != "assistant":
        return None
    if any(m.role != ("user" if i % 2 == 0 else "assistant") for i, m in enumerate(body)):
        return None
    return out


def iter_smoltalk(subset: str, limit: int, seed: int = 0) -> Iterator[Conversation]:
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceTB/smoltalk", subset, split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=5000)
    n = 0
    for ex in ds:
        msgs = _clean(ex["messages"])
        if msgs is None:
            continue
        yield Conversation(msgs, None, False, f"smoltalk/{subset}")
        n += 1
        if n >= limit:
            return


def iter_smol_smoltalk(limit: int, seed: int = 0, max_chars: int = 2500, max_reply_chars: int = 1000) -> Iterator[Conversation]:
    """SmolTalk's sub-1B variant (the SFT data of SmolLM2-135M/360M-Instruct): shorter, simpler conversations.

    We additionally keep only compact ones (<= max_chars total, replies <= max_reply_chars): a 100M model
    answers short things correctly and long things fluently-but-wrongly, so we train it on the former.
    """
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True).shuffle(seed=seed, buffer_size=20_000)
    n = 0
    for ex in ds:
        msgs = _clean(ex["messages"])
        if msgs is None or sum(len(m.content) for m in msgs) > max_chars:
            continue
        if any(m.role == "assistant" and len(m.content) > max_reply_chars for m in msgs):
            continue
        yield Conversation(msgs, None, False, f"smol-smoltalk/{ex.get('source', 'mix')}")
        n += 1
        if n >= limit:
            return


_ANS_RE = re.compile(r"The answer is:?\s*(.+?)\s*$", re.S)


def iter_metamathqa(limit: int, seed: int = 0, max_chars: int = 1200) -> Iterator[Conversation]:
    """MetaMathQA (augmented GSM8K/MATH *train* sets): chain-of-thought -> hidden reasoning."""
    from datasets import load_dataset
    ds = load_dataset("meta-math/MetaMathQA", split="train", streaming=True).shuffle(seed=seed, buffer_size=10_000)
    n = 0
    for ex in ds:
        resp = ex["response"].strip()
        m = _ANS_RE.search(resp)
        if not m:
            continue
        reasoning = resp[:m.start()].strip()
        if not reasoning or len(reasoning) > max_chars or len(ex["query"]) > max_chars:
            continue
        msgs = [Message.user(ex["query"].strip()), Message.assistant(f"The answer is {m.group(1).rstrip('.')}.", reasoning)]
        yield Conversation(msgs, None, True, "metamathqa")
        n += 1
        if n >= limit:
            return


def iter_gsm8k_train() -> Iterator[Conversation]:
    from datasets import load_dataset
    for ex in load_dataset("openai/gsm8k", "main", split="train"):
        body, _, final = ex["answer"].partition("####")
        reasoning = re.sub(r"<<[^>]*>>", "", body).strip()
        if not reasoning or not final.strip():
            continue
        msgs = [Message.user(ex["question"].strip()), Message.assistant(f"The answer is {final.strip()}.", reasoning)]
        yield Conversation(msgs, None, True, "gsm8k_train")
