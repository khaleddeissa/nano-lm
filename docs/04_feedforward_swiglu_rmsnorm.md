# 04 · Feed-forward (SwiGLU), RMSNorm, residuals

Code: `model/mlp.py`, `model/norm.py`, `model/block.py`.

## What the feed-forward network does
Attention moves information *between* tokens. The FFN processes each token *independently*, applying non-linear "thinking" and
(empirically) storing a lot of the model's factual knowledge. It holds about 75% of each layer's parameters (4.7M vs 1.6M for attention).

Original transformer: `FFN(x) = W₂ · ReLU(W₁ x)`.

### SwiGLU (Llama, Qwen, PaLM, …)
```
FFN(x) = W_down · ( SiLU(W_gate x)  ⊙  (W_up x) )        SiLU(z) = z · sigmoid(z)
```
Two parallel projections up: one is passed through the SiLU non-linearity and acts as a learned, per-feature **gate** on the other
(⊙ = element-wise product). Gated units consistently beat ReLU/GELU at equal parameter count.

Three matrices instead of two → to keep parameters comparable the hidden size is ≈ 8/3 · dim:
8/3 × 768 = 2048 = `ffn_dim`. (Llama rounds to a multiple of 256; our 100M preset lands exactly on 2048.)
Per layer: 3 × 768 × 2048 = 4.7M parameters vs 1.6M in attention.

## RMSNorm
Deep networks need normalised activations to train stably. LayerNorm subtracts the mean and divides by the standard deviation.
**RMSNorm** only rescales by the root-mean-square and has no bias:

```
RMSNorm(x) = x / sqrt(mean(x²) + ε) · g          (g: learned per-channel gain)
```
Cheaper and just as good (the mean-centering turned out to be unnecessary). The statistics are computed in **fp32** even when
activations are fp16 (`norm.py`), because squaring fp16 values overflows easily.

## Pre-norm residual block
```
        x ──────────────┐
        │               │
   RMSNorm → Attention ─┴─► (+) ── x₁ ──────────┐
                                  │             │
                       RMSNorm → SwiGLU ────────┴─► (+) ──► out
```
* **Residual connections** (`x + f(x)`) give gradients a direct path through all layers and make each layer "refine" the stream
  instead of rewriting it.
* **Pre-norm** (norm *before* each sub-layer, as shown) trains more stably than the original post-norm and is universal today.
* **No bias terms** anywhere (Llama/Qwen style): fewer parameters, no accuracy loss.
* A final RMSNorm (`model.norm`) is applied after the last block, before the output head.

## Initialization
All weights ~ N(0, 0.02). The two layers that *write into the residual stream* (`attn.wo`, `mlp.w_down`) are initialised
smaller, `0.02/√(2·n_layers)`, so that after 24 additions (12 layers × 2) the stream's variance stays ≈ constant (GPT-2 trick).
