# 02 · Embeddings and rotary position encoding (RoPE)

Code: `model/transformer.py` (`tok_emb`), `model/rope.py`.

## Token embeddings
`nn.Embedding(vocab_size, dim)` is a lookup table: id → vector of 768 numbers. Training moves these vectors so that tokens
used in similar contexts end up close together. The vectors form the **residual stream**, the "workbench" every layer reads from
and adds to.

### Tied embeddings
The output layer (`lm_head`) turns a final 768-vector back into 32,000 scores. With `tie_embeddings=True` it *reuses the
embedding matrix* (transposed). Why: saves 24.6M parameters and ties "what a token means" to "when to predict it".
Big models (≥7B) often untie; small ones almost always tie. Note that this is why `save_weights` skips `lm_head.weight`
(`model/loading.py`): it is the same tensor.

## Position information
Attention treats its input as an unordered *set*; without position information "dog bites man" = "man bites dog".

| method | idea | used by |
|---|---|---|
| learned absolute | one trained vector per position, added to embeddings | GPT-2 |
| sinusoidal | fixed sin/cos added to embeddings | original Transformer |
| **RoPE** | *rotate* queries and keys by an angle ∝ position | Llama, Qwen, Mistral, Gemma, … |
| ALiBi | add a distance penalty to scores | BLOOM, MPT |

## RoPE
Split each head vector (size `d=64`) into `d/2` pairs. Treat pair `i` as a 2-D point and rotate it by angle `m·θᵢ` where `m`
is the token position and `θᵢ = base^(-2i/d)` (`base = rope_theta = 500,000`):

```
[x₂ᵢ, x₂ᵢ₊₁]  →  [ x₂ᵢ·cos(mθᵢ) − x₂ᵢ₊₁·sin(mθᵢ) ,  x₂ᵢ·sin(mθᵢ) + x₂ᵢ₊₁·cos(mθᵢ) ]
```
(Our code uses the equivalent "half-split" layout: pair element `i` with element `i + d/2` — `apply_rope`.)

**The key property:** the dot product of a query at position `m` and a key at position `n` depends only on `m − n`:
`⟨R(m)q, R(n)k⟩ = ⟨q, R(n−m)k⟩`. So attention automatically sees *relative* distance, with no extra parameters.
Low-index pairs rotate fast (fine, local position); high-index pairs rotate slowly (coarse, long-range).

* `rope_theta`: a larger base (Llama 3: 500k) slows the rotations, which helps long contexts. Ours is 500k although the window is
  just 2048 — it costs nothing and mirrors Llama 3.
* RoPE is applied to **q and k only**, never to v, and *after* QK-norm.

## Implementation details worth noticing
* `RotaryEmbedding` is deliberately **not an `nn.Module`**. `model.half()` casts every floating buffer to fp16, and cos/sin
  tables in fp16 lose precision at large positions. We rebuild the fp32 tables lazily per device instead.
* `apply_rope` does its math in fp32 and casts back.
* In incremental decoding the model asks for positions `[start, start+T)` where `start = kv_cache.length` — the cache length *is* the
  position of the next token ([11](11_kv_cache_and_prompt_caching.md)).

## Extending context (not implemented — exercise)
Train at 2048, then rescale `θ` or the positions (linear interpolation, NTK-aware, YaRN) and fine-tune briefly to reach
8k–128k. Llama 3.1 does exactly this.
