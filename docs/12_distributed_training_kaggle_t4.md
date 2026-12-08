# 12 · Training on Kaggle's 2× T4: distributed training, memory, sessions

Code: `training/distributed.py`, `training/trainer.py`, `training/hub.py`, `notebooks/nano-lm-2-training.ipynb`.

## The hardware
| | NVIDIA T4 (×2 on Kaggle) |
|---|---|
| memory | 16 GB each (~15 GB usable), **not pooled** |
| fp16 tensor cores | yes (≈ 65 TFLOPS peak, much less in practice) |
| bf16 | **no** (Ampere+) → we use fp16 + loss scaling ([06](06_training_pretraining.md)) |
| FlashAttention-2 | **no** (needs sm80+) → PyTorch's memory-efficient SDPA kernel is used |
| link between GPUs | PCIe (no NVLink) |
| session | up to 12 h, ~30 GPU-h/week quota |

## Data parallelism (DDP) in one picture
```
          ┌── GPU 0: full model copy, batch shard A ──► grads gA ─┐
 step ───►│                                                       ├─ all-reduce (average) ─► identical update on both
          └── GPU 1: full model copy, batch shard B ──► grads gB ─┘
```
`torchrun --standalone --nproc_per_node=2 -m scripts.pretrain` starts **two processes**, one per GPU
(`RANK`, `LOCAL_RANK`, `WORLD_SIZE` env vars → `init_distributed`). `DistributedDataParallel` all-reduces gradients during
`backward`, so both replicas stay identical. Notes from the code:

* **No data loader sync needed:** each rank computes its own slice with the pure function `get_train(step, micro, rank)`.
* **`no_sync()`** on all but the last micro-batch of a step: gradients are communicated once per optimizer step, not per micro-batch.
* **Stop decisions** are made on rank 0 and broadcast (`broadcast_flag`) every step, so both ranks stop on the same step —
  otherwise one would wait forever in an all-reduce (deadlock).
* Only rank 0 logs, saves and uploads; losses are averaged across ranks for logging.
* Speed-up: typically ~1.7–1.9× over one GPU for a model this size (the PCIe all-reduce of 100M parameters is small relative to compute) — not measured here; compare `tok/s` with a single-GPU run.

## Memory budget (why nano-100m fits and nano-1b does not)
Mixed-precision AdamW keeps per parameter: fp32 weight 4 B + fp32 gradient 4 B + two fp32 Adam moments 8 B = **16 B**.
DDP replicates all of it on every GPU.

| model | params | weights + grads + Adam | fits one 15 GB T4? |
|---|---|---|---|
| nano-100m | 100M | **1.6 GB** (+ activations, a few GB at micro-batch 2) | yes |
| nano-1b | 1.04B | **16.6 GB** | **no**, before any activation |
| nano-2b | 2.0B | **32 GB** | no |

Activations scale with `micro_batch × seq_len × layers × dim`; the logits tensor `micro_batch × 2048 × 32000` (×4 B in fp32 for
the loss) is itself ≈ 0.5 GB per micro-batch of 2. If you hit *CUDA out of memory*: `GRAD_CHECKPOINT = True`, or halve
`micro_batch` and double `grad_accum` (global batch unchanged).

### What would be needed for 1B / 2B
1. **Shard the optimizer/gradients/weights** across GPUs (PyTorch FSDP or DeepSpeed ZeRO-3): 16.6 GB / 2 = 8.3 GB each.
2. **Activation checkpointing** (`model.gradient_checkpointing = True`, already implemented) and a small micro-batch.
3. An 8-bit optimizer or CPU offload to make more room.
4. And, decisively, **compute**: ≈ 6 × params FLOPs per token. At a realistic ~16 TFLOPS total for two T4s that is only ~2–3k tokens/s
   for 1B → ~100M tokens in a full 12 h session (my arithmetic, not a measurement). A 1B model needs billions to hundreds of billions
   of tokens (Llama-3.2-1B saw ~9T) to be useful.

So `nano-1b`/`nano-2b` exist so that you can *instantiate, inspect and count* a Llama-shaped model with the same code; the T4
notebook trains `nano-100m`. (Verified: both presets build and run a forward pass on PyTorch's `meta` device and their parameter counts match `ModelConfig.num_params()`; instantiating them for real needs ≥ 6 GB / 12 GB of RAM.)

## Surviving Kaggle's session limit
* The trainer stops cleanly after `--max_minutes` (notebook: `MAX_MINUTES = 600`), saving weights **and** optimizer/scaler state.
* Every `--save_every` steps a checkpoint is written locally; every `--hub_every` steps (and at the end) it is **uploaded to
  Hugging Face in a background thread** (`HubSync.upload_checkpoint`, `create_commit(run_as_future=True)`). Before the next local
  save the trainer waits for the previous upload so a file is never overwritten mid-upload.
* Hub layout:
  ```
  <repo>/tokenizer.json
  <repo>/pretrain/model.safetensors      fp32 weights (resumable)      <repo>/sft/model.safetensors
  <repo>/pretrain/training_state.pt      optimizer + scaler + step     <repo>/sft/training_state.pt
  <repo>/pretrain/config.json            <repo>/pretrain/model_fp16.safetensors  (written when the stage finishes)
  ```
  The completed run is hosted at [`khaledeissa/nano-lm`](https://huggingface.co/khaledeissa/nano-lm) (private; repository access is required). Its final SFT inference export is `sft/model_fp16.safetensors`, alongside `tokenizer.json` and the resumable training state.
* New session → run the same notebook cell → `restore_from_hub()` downloads the checkpoint → the trainer verifies the run
  signature and continues **bit-exactly** at the saved step (`tests/test_training.py::test_resume_is_bit_exact`).
* **Don't change** `TOTAL_TOKENS`, LR, `SEQ_LEN` or the global batch between sessions: resume will refuse (it protects you from a
  silently wrong LR schedule).

## Expected time (estimates — I could not run on T4 hardware here)
Roughly 10–20k tokens/s in total → 300M pre-training tokens ≈ 4–8 h; SFT (≈ 45M tokens/epoch × 3) ≈ 2–4 h. The log line
`tok/s=` gives the real figure within the first minute; scale `TOTAL_TOKENS` to fit your quota.

## Troubleshooting
| symptom | fix |
|---|---|
| NCCL error / hang at start | notebook sets `NCCL_P2P_DISABLE=1`, `NCCL_IB_DISABLE=1`; or run single-GPU with `python -m scripts.pretrain` and double `grad_accum` |
| CUDA OOM | `GRAD_CHECKPOINT=True` or smaller micro-batch |
| `Run configuration differs from the checkpoint` | you changed a setting; revert it, or delete `checkpoints/<stage>` to start over |
| loss `nan` | LR too high → 3e-4; check `gnorm` in the log |
| "Tokenizer does not match" | data and tokenizer come from different runs; rebuild with notebook 1 |
