# 03 · Attention, grouped-query attention and QK-norm

Code: `model/attention.py`.

## Self-attention in four lines
Each token produces a **query** ("what am I looking for?"), a **key** ("what do I contain?") and a **value** ("what do I
hand over if selected?"):

```
Q = x·Wq     K = x·Wk     V = x·Wv
scores = Q·Kᵀ / √head_dim          # how relevant is token j to token i
weights = softmax(scores + causal_mask)
out = weights · V ;   y = out·Wo
```
* `/√head_dim` keeps scores from growing with dimension (which would make softmax saturate).
* **Causal mask:** token *i* may only look at tokens ≤ *i* — otherwise training on "predict the next token" would be cheating.
* **Multi-head:** do this with several independent (q,k,v) subspaces ("heads") in parallel, concatenate, project with `Wo`.
  Different heads learn different relations (previous token, matching brackets, subject↔verb…).

## Shapes for nano-100m (dim 768, 12 query heads, head_dim 64)
```
x         [B, T, 768]
q = wq(x) [B, T, 768] → view [B, T, 12, 64] → transpose [B, 12, T, 64]
k = wk(x) [B, T, 256] → view [B, T,  4, 64] → transpose [B,  4, T, 64]     (4 KV heads!)
v = wv(x) same as k
```

## Grouped-query attention (GQA)
Classic multi-head attention (MHA) has as many K/V heads as Q heads. During generation the **K/V of every previous token
is stored** (the KV cache, [11](11_kv_cache_and_prompt_caching.md)), and reading that memory is the bottleneck.

| variant | K/V heads | KV-cache per token (nano-100m, fp16) | quality |
|---|---|---|---|
| MHA | 12 | 12 layers × 2 × 12 × 64 × 2 B = **36.9 KB** | best |
| **GQA (ours)** | **4** | **12.3 KB** (3× smaller) | ≈ MHA |
| MQA | 1 | 3.1 KB | slightly worse |

Full 2048-token cache: 25 MB (GQA) vs 75 MB (MHA). Llama 2-70B, Llama 3, Qwen, Mistral all use GQA.
Implementation: every group of `n_rep = n_heads // n_kv_heads = 3` query heads shares one K/V head — K/V are `expand`ed to 12
heads just before the attention call.

## QK-norm
`q` and `k` pass through an RMSNorm over `head_dim` (learned scale) *before* RoPE. It bounds the size of the
attention logits, which removes a classic source of training instabilities (loss spikes) — important because we train in fp16
with a larger learning rate. Used by Qwen3, Gemma 3, OLMo 2. Disable with `qk_norm=False`.

## Three masking cases (the `if` at the end of `Attention.forward`)
| situation | q length T, keys S | call |
|---|---|---|
| training / empty cache | T = S | `is_causal=True` (fast fused kernel) |
| decoding one token | T = 1 | no mask: the new token may see all S keys |
| prefill after a cached prefix | 1 < T < S | explicit mask `tril(diagonal = S − T)`: query *i* sees keys `0 … i + (S−T)` |

The third case is what makes prompt caching ([11](11_kv_cache_and_prompt_caching.md)) possible; `tests/test_model.py` proves
that all paths give identical logits to a plain full forward pass.

## `scaled_dot_product_attention`
We call PyTorch's fused `F.scaled_dot_product_attention`. It never materialises the T×T score matrix. FlashAttention-2 needs
Ampere (sm80+); the T4 is sm75, so PyTorch silently uses its memory-efficient kernel — still O(T) memory.
Writing the 6 lines of "naive" attention yourself is a great exercise (compare outputs with `torch.allclose`).
