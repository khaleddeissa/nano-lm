# 05 · The whole model on one page

Code: `model/transformer.py` (`NanoLM`), `config/model_config.py`.

```
 token ids [B, T]
      │  tok_emb (vocab 32000 → 768)
      ▼
   x [B, T, 768] ───────────────────────────────────────────┐ residual stream
      │   ┌──────────────── × 12 blocks ────────────────┐   │
      │   │ x += Attention(RMSNorm(x))   (GQA + RoPE)   │   │
      │   │ x += SwiGLU(RMSNorm(x))                     │   │
      │   └─────────────────────────────────────────────┘   │
      ▼
   RMSNorm
      │  lm_head (768 → 32000, weights tied with tok_emb)
      ▼
 logits [B, T, 32000]  ── softmax ──► P(next token) at every position
```

## Forward pass in code (simplified)
```python
x = self.tok_emb(input_ids)
cos, sin = self.rope.get(start, T, device)      # start = kv_cache.length when decoding
for i, layer in enumerate(self.layers):
    x = layer(x, cos, sin, kv_cache, i)
x = self.norm(x)
logits = self.lm_head(x)
```

## Where do the 100.1M parameters live?
| part | formula | params |
|---|---|---|
| embedding (shared with output) | 32000 × 768 | 24.6M |
| attention per layer | q 768² + k 768·256 + v 768·256 + o 768² (+ QK-norm) | 1.57M |
| SwiGLU per layer | 3 × 768 × 2048 | 4.72M |
| norms per layer | 2 × 768 | 1.5k |
| 12 layers | 12 × (1.57 + 4.72)M | 75.5M |
| **total** | | **100.1M** |

`ModelConfig.num_params()` computes this analytically and `tests/test_model.py` checks it equals the real count.
Run `python -m scripts.count_params` for all presets (`nano-mini` ≈ 2.5M is the CPU-trainable one).

## Training loss (next-token prediction)
Position *t* predicts token *t+1*. In `forward(labels=...)`: `logits[:, :-1]` is compared with `labels[:, 1:]` using cross-entropy;
label `-100` means "ignore" (used for padding and for prompt tokens during SFT, [07](07_sft_chat_format_loss_masking.md)).
At initialisation the loss is ≈ ln(32000) = **10.37** (uniform guess); a good small model reaches ≈ 3.3–3.8 on web text.

## Config, saving, loading
`ModelConfig` is a plain dataclass. Weights are saved as **safetensors** (safe, fast, no pickle) with the config JSON in the file's
metadata, so `load_model(path)` rebuilds the right architecture from the file alone. Training state (optimizer, scaler, step)
lives in a sibling `.training.pt`, tied to the weights by a SHA-256 ([06](06_training_pretraining.md)).

## Memory-saving switch: gradient checkpointing
`model.gradient_checkpointing = True` re-computes each block's activations during backward instead of storing them
(~30% slower, far less memory). Tested to give identical gradients.

## Choosing sizes (rules of thumb)
* `head_dim` 64 or 128; `n_heads × head_dim ≈ dim`.
* `n_kv_heads` = `n_heads / 3…8`.
* `ffn_dim ≈ 8/3 · dim`.
* Depth vs. width: for fixed parameters, moderately deep (12–32 layers) works best at this scale.
* Compute-optimal data (Chinchilla): ≈ 20 tokens per parameter → 2B tokens for 100M params. We train on ~0.3B, so the model is
  *under-trained* by 7× — fine for learning, the main reason answers are imperfect.
