# 06 · Pre-training

Code: `training/trainer.py`, `training/optim.py`, `training/checkpoint.py`, `data/batching.py`, `scripts/pretrain.py`.

## The objective
Given a window of text, predict every next token. Loss = average cross-entropy `−log P(correct next token)`.
Nothing else: facts, grammar and some reasoning emerge because predicting text well requires them.
Pre-training teaches *language and knowledge*; it does **not** teach "be an assistant" ([07](07_sft_chat_format_loss_masking.md)).

## Data pipeline
1. Stream documents from three corpora ([13](13_datasets.md)), tokenize, append `<|endoftext|>` after each document.
2. Concatenate everything into **one flat `uint16` file** (`train.bin`; vocab < 65,536 so 2 bytes per token).
3. Training samples are consecutive non-overlapping windows of `seq_len = 2048` tokens (documents may be cut or glued — standard
   "packing", no padding wasted). The EOS token marks boundaries.
4. A fixed permutation (seeded by `seed + epoch`) decides the order; `np.memmap` reads rows lazily, so RAM use is tiny.

**Deterministic batches.** `batch = f(step, micro_step, rank)` — a pure function. Resuming needs *no data-loader state*,
only the step number. (`PretrainBatcher.get_train`)

## Batch size, micro-batches and gradient accumulation
We want ~131k tokens per optimizer step but a T4 can only hold a few sequences. So each step runs several small forward/backward
passes and **sums gradients** before one optimizer update:

```
global batch = micro_batch × grad_accum × n_gpus = 4 × 8 × 2 = 64 sequences = 64 × 2048 = 131,072 tokens/step
steps for 300M tokens = 300e6 / 131,072 ≈ 2,288
```
Each loss is divided by `grad_accum` so the sum equals the average over the global batch. (`trainer.py`)

## Optimizer: AdamW with the usual recipe
* AdamW (β = 0.9, 0.95, ε = 1e-8), peak learning rate **6e-4**.
* **Weight decay 0.1 only on 2-D matrices** — never on norm gains or the embedding table (`optim.build_optimizer`).
* **Gradient clipping** at global norm 1.0 — a safety net against loss spikes. The log prints `gnorm`.
* **Schedule:** linear warm-up for 100 steps (Adam's second-moment estimates are unreliable at the start), then cosine decay to
  10% of peak:

```
lr(t) = min_lr + ½(max_lr − min_lr)(1 + cos(π · (t − warmup)/(total − warmup)))
```

## Mixed precision on a T4: fp16 + loss scaling
Weights stay in **fp32** (master copy); matmuls run in **fp16** under `torch.autocast` for speed and memory (T4 tensor cores).
fp16 has a narrow range: tiny gradients underflow to 0. `GradScaler` multiplies the loss by a large factor before `backward`,
unscales the gradients before the optimizer step, and skips the step (lowering the scale) if it sees `inf`/`nan`.
**The T4 has no bf16** (Ampere+ only). On an A100/H100 `amp_setup` picks bf16 automatically and needs no scaler.

## Checkpoints and exact resume
Every `save_every` steps rank 0 writes `latest.safetensors` (weights) and `latest.training.pt` (AdamW moments, scaler, step,
run signature, SHA-256 of the weights). On resume:
1. the weights/state hash must match (otherwise files were mixed up),
2. the run **signature** (global batch, seq_len, total steps, LR, seed, data + tokenizer fingerprints) must match, else it refuses —
   changing these mid-run silently corrupts the schedule,
3. state is restored and training continues at the saved step with the *same data order*.

`tests/test_training.py::test_resume_is_bit_exact` trains 6 steps straight and 3+resume+3, and asserts every weight is
**bit-identical**.

## Reading the logs
```
step 120/2288 | loss=5.4120 | tok/s=14800 | lr=6.00e-04 | gnorm=0.71
[eval] step 250 | val_loss=4.9013
```
* loss starts at ≈ 10.4 (= ln 32000), falls fast to ~6, then slowly. Ending around 3.3–3.8 is typical for this budget.
* `val_loss` ≈ train loss means no over-fitting (we see each token < 1 time).
* `gnorm` spikes ≫ 5 or `loss=nan` → lower the LR.
* `tok/s` is total across both GPUs. In the completed Kaggle run it varied during startup, then generally reached about 20–22k tokens/s.

## Recorded nano-100m run

The final 2×T4 run completed **2,288 steps** and processed the configured **300M tokens**. Final training loss was **3.3312**; the last recorded
validation loss was **3.2419 at step 2,250**. Validation uses up to 20 batches, so this value is a sample estimate rather than a full pass over the
validation file.

![nano-100m pre-training training and validation loss](results/nano_100m_pretraining_loss.png)

## Scale reality check
| | tokens seen | tokens/param |
|---|---|---|
| nano-100m here | 0.3B | 3 |
| Chinchilla-optimal for 100M | 2B | 20 |
| SmolLM2-135M | 2,000B | ~15,000 |

Small models today are trained *far* past Chinchilla-optimal because inference cost, not training cost, dominates.
Our run is a faithful miniature of the pipeline, not of the compute.
