import pytest
import torch

from nano_lm.config import get_config
from nano_lm.inference import ContextLengthExceeded, NanoEngine, PromptCache, SamplingParams
from nano_lm.model import NanoLM


def make_engine(tok, **kw):
    torch.manual_seed(0)
    cfg = get_config("nano-tiny", vocab_size=tok.vocab_size)
    return NanoEngine(NanoLM(cfg), tok, device="cpu", dtype=torch.float32, **kw)


GREEDY = SamplingParams(temperature=0.0, max_new_tokens=24, repetition_penalty=1.0)


def test_prompt_cache_gives_identical_output(tok):
    cached = make_engine(tok)
    plain = make_engine(tok, use_prompt_cache=False)
    prompt_a = list(range(20, 60))
    prompt_b = prompt_a[:30] + [100, 101, 102, 103, 104]   # shares a 30-token prefix with A

    cached.generate(prompt_a, GREEDY)                      # warms the cache
    out_c, st = cached.generate(prompt_b, GREEDY)
    out_p, st_p = plain.generate(prompt_b, GREEDY)

    assert out_c == out_p                                   # caching never changes the result
    assert st.cached_tokens == 30 and st_p.cached_tokens == 0
    assert cached.prompt_cache.stats.hits == 1


def test_cache_reuses_previous_generation_too(tok):
    e = make_engine(tok)
    p = list(range(10, 40))
    out, _ = e.generate(p, GREEDY)
    follow_up = p + out + [7, 8, 9]                        # like the next agent round
    _, st = e.generate(follow_up, GREEDY)
    assert st.cached_tokens >= len(p)


def test_stream_equals_generate(tok):
    e = make_engine(tok, use_prompt_cache=False)
    p = list(range(30, 50))
    assert list(e.stream_tokens(p, GREEDY)) == e.generate(p, GREEDY)[0]


def test_seeded_sampling_is_reproducible(tok):
    e = make_engine(tok, use_prompt_cache=False)
    sp = SamplingParams(temperature=1.0, seed=123, max_new_tokens=16)
    p = list(range(30, 50))
    assert e.generate(p, sp)[0] == e.generate(p, sp)[0]


def test_never_generates_pad_or_reserved(tok):
    e = make_engine(tok, use_prompt_cache=False)
    out, _ = e.generate(list(range(30, 40)), SamplingParams(temperature=1.5, max_new_tokens=60, top_k=0, top_p=1.0))
    assert not set(out) & {tok.pad_id, *tok.reserved_ids}


def test_max_new_tokens_and_context_limit(tok):
    e = make_engine(tok, use_prompt_cache=False)
    out, st = e.generate(list(range(30, 40)), SamplingParams(temperature=0.0, max_new_tokens=5))
    assert len(out) <= 5
    fits = [30 + (i % 100) for i in range(e.max_context - 20)]
    out, st = e.generate(fits, SamplingParams(temperature=0.0, max_new_tokens=50))
    assert len(out) <= 20
    too_long = [30 + (i % 100) for i in range(e.max_context - 3)]
    with pytest.raises(ContextLengthExceeded):
        e.generate(too_long, SamplingParams(temperature=0.0, max_new_tokens=50))


def test_prompt_cache_lru_eviction(tok):
    from nano_lm.model import KVCache
    cfg = get_config("nano-tiny", vocab_size=300)
    pc = PromptCache(max_entries=2, min_prefix=2)
    for base in (0, 100, 200):
        c = KVCache(cfg); c.advance(10)
        pc.store(list(range(base, base + 10)), c)
    assert len(pc.entries) == 2
    assert pc.lookup(list(range(0, 10)))[0] is None       # oldest was evicted


def test_loop_guard_detects_repetition():
    from nano_lm.inference.engine import is_looping
    assert is_looping([5, 6, 7] * 4) and is_looping([9] * 8)
    assert not is_looping([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    assert not is_looping([5, 6] * 3)            # only 3 repeats of a 2-token pattern: legitimate


def test_default_sampling_is_accuracy_friendly():
    p = SamplingParams()
    assert p.temperature <= 0.3 and p.repetition_penalty == 1.0
