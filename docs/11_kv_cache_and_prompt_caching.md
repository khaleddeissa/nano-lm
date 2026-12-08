# 11 · The KV cache and prompt caching

Code: `model/kv_cache.py`, `inference/prompt_cache.py`, `inference/engine.py`, tests in `tests/test_model.py`, `tests/test_inference.py`.

## Problem: re-reading everything for every new token
To predict token *n+1*, attention needs the **keys and values of tokens 1…n** ([03](03_attention_gqa.md)). They do not change when a
new token arrives (causal attention: token *i* only depends on tokens ≤ *i*). Recomputing them each step would make generating n tokens
cost O(n²) forward work. So we **cache K and V per layer** and each decode step only computes the new token's q/k/v.

## Layout (`KVCache`)
```
k, v : [n_layers, batch, n_kv_heads, max_len, head_dim]   (pre-allocated, fp16 on GPU)
length : number of positions filled
update(layer, k_new, v_new)  → write at [length : length+T], return the filled slice
advance(T)                   → length += T   (called once per forward, after the last layer)
```
Memory for nano-100m at 2048 tokens: 12 × 2 × 4 × 2048 × 64 × 2 B ≈ **25 MB** (GQA made this 3× smaller than MHA).
nano-1b: 67 MB. The model reads `kv_cache.length` to know the RoPE position of the next token.
`tests/test_model.py::test_kv_cache_matches_full_forward` proves that prefill + token-by-token decode produces the *same logits*
as one full forward pass (to 1e-4).

## Prompt caching: reuse across requests
In an agent, consecutive requests share a long prefix: the system prompt + tool schemas (≈ 700+ tokens with several tools), the
earlier chat turns (or the compacted history note used by the CLI), and — in a tool loop — the whole previous round. The K/V of that prefix is **already computed**; only the new
suffix needs a forward pass.

`PromptCache` (an LRU of up to 8 entries) stores `(token_ids, K, V)` snapshots:
```
lookup(ids): for each entry, n = length of the common prefix of entry.tokens and ids  → pick the largest n  (≥ min_prefix)
engine: cache.restore(entry.K, entry.V, n);   prefill only ids[n:]
after generation: store((prompt + generated)[:cache.length], cache)
store(): an existing entry that is a prefix of the new sequence is replaced (no duplicates); evict least-recently-used
```
Because causal K/V only depend on earlier tokens, truncating a stored sequence at *any* position is valid — we don't need exact
whole-prompt matches (this is "prefix caching" as in vLLM/SGLang and the same idea behind Anthropic's/OpenAI's prompt caching).
Storing the *generated* tokens too is what makes the tool loop cheap: round 2's prompt = round 1's prompt + round 1's answer + the tool result.

Attention then runs the **third masking case** from [03](03_attention_gqa.md): the new tokens attend to all cached positions plus
(causally) to each other.

## Measured effect
`nano-100m` (random weights, 1 CPU core), 1,500-token shared prefix + 5–6 new tokens:

| | prefill time | tokens computed |
|---|---|---|
| cold | 2.55 s | 1505 |
| warm (prefix cached) | **0.08 s** | 6 |

≈ **34× faster prefill**. On a GPU the absolute numbers are smaller but the ratio is the same story: cost ∝ *uncached* tokens.

## Correctness guarantees (tested)
* `test_prompt_cache_gives_identical_output`: with vs without the cache, greedy output is **identical**, and `cached_tokens` is exactly the shared prefix.
* `test_cache_reuses_previous_generation_too`, `test_prompt_cache_lru_eviction`, and the agent test `streamed.usage.cached_tokens > 0`.

## Where you see it
`AgentOutput.usage.cached_tokens` (cf. `cache_read_input_tokens` in hosted APIs) and `engine.prompt_cache.stats`
(`lookups`, `hits`, `tokens_reused`). In `scripts.chat`, `/stats` prints them; `--no_cache` turns the cache off.

## Caveats
* The cache lives in process memory (not shared between processes) and is keyed by **token ids**: a re-tokenisation that differs by
  one token truncates the reusable prefix at that point (still correct, just less reuse). Our chat template renders the same
  message the same way every time, so tool loops hit the cache reliably.
* Real servers use *paged* KV memory (PagedAttention) to avoid fragmentation and to share prefixes between concurrent requests.
