# 14 · Glossary and where to go next

## Glossary
| term | meaning |
|---|---|
| token | a piece of text mapped to an integer id |
| embedding | the vector a token id is looked up as |
| residual stream | the running per-token vector that every layer adds to |
| logits | raw scores over the vocabulary; softmax turns them into probabilities |
| head / head_dim | one attention "subspace" / its width |
| GQA | grouped-query attention: several query heads share one K/V head |
| RoPE | rotary position embedding: rotates q/k by position-dependent angles |
| QK-norm | RMSNorm applied to queries and keys for stable attention logits |
| SwiGLU | gated feed-forward: `W_down(SiLU(W_gate x) ⊙ W_up x)` |
| RMSNorm | normalise by root-mean-square, no mean subtraction, no bias |
| pre-norm | normalisation before each sub-layer |
| KV cache | stored keys/values of past tokens so decoding is incremental |
| prefill / decode | processing the prompt in parallel / generating one token at a time |
| prompt (prefix) cache | reusing KV of a previously seen prompt prefix across requests |
| perplexity | `exp(loss)`; "how many tokens the model is torn between" |
| SFT | supervised fine-tuning on example conversations |
| loss mask | which tokens contribute to the loss (assistant tokens only in SFT) |
| gradient accumulation | summing gradients over micro-batches before one optimizer step |
| DDP | data-parallel training; gradients all-reduced between GPUs |
| fp16 / bf16 | 16-bit float formats; fp16 needs loss scaling, bf16 (Ampere+) does not |
| chain-of-thought | writing intermediate reasoning before the answer |
| tool call | model-emitted request to run a function; the host executes it |
| temperature / top-k / top-p | sampling knobs (randomness / candidate count / probability mass) |

## Possible extensions (roughly in order of implementation effort)
1. **Verify attention by hand.** Re-implement `Attention.forward` with explicit softmax and a mask; `torch.allclose` against SDPA.
2. **Plot RoPE.** Show that `⟨R(m)q, R(n)k⟩` depends only on `m−n` (hint: `apply_rope` on constant vectors).
3. **Ablate.** Turn off `qk_norm`, `tie_embeddings`, or use MHA (`n_kv_heads = n_heads`) in `nano-tiny` and compare loss/KV memory.
4. **Look at your tokenizer.** Which are the longest tokens? How many tokens is a 100-digit number? A Python function?
5. **Temperature lab.** Same prompt, T ∈ {0, 0.3, 0.7, 1.2}, 10 seeds each.
6. **Add a tool** (e.g. `read_file` with path validation): schema → 300 synthetic examples → SFT → `scripts.evaluate`.
7. **Cache lab.** Print `usage.cached_tokens` for a 6-turn tool conversation; disable the cache; compare latency.
8. **Rejection-sampling fine-tuning (STaR).** Sample `/think` solutions, keep correct ones, train on them ([08](08_reasoning_thinking.md)).
9. **Sliding-window attention.** Limit each query to the last W keys (mask + cache eviction); measure the long-context effect.
10. **Mixture-of-Experts.** Replace the SwiGLU with 4 experts + top-2 router + load-balancing loss.
11. **Speculative decoding.** Draft 4 tokens with `nano-tiny`, verify them with `nano-100m` in one forward pass.
12. **Continuous batching.** Serve several requests per forward pass with a shared, paged KV cache.
13. **Preference tuning (DPO).** Build chosen/rejected pairs (correct vs. wrong arithmetic) and implement the DPO loss.
14. **Quantise.** int8 weight-only quantisation of the linear layers; measure speed, memory and perplexity change.

## Reading list
* Vaswani et al., *Attention Is All You Need* (2017) — the transformer.
* Su et al., *RoFormer* (2021) — RoPE. · Shazeer, *GLU Variants Improve Transformer* (2020) — SwiGLU. · Zhang & Sennrich, *RMSNorm* (2019).
* Ainslie et al., *GQA* (2023). · Dehghani et al. / Qwen3 report — QK-norm.
* Hoffmann et al., *Training Compute-Optimal LLMs* (Chinchilla, 2022).
* Allal et al., *SmolLM2* (2025) — how a 135M–1.7B model is trained today; the closest "real" relative of this project.
* Penedo et al., *FineWeb* (2024) — web data curation. · Karpathy, *nanoGPT* and *Let's build GPT* — the classic minimal implementation.
* Kwon et al., *PagedAttention / vLLM* (2023) — production KV-cache management.
