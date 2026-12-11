# 00 · Overview: how a small LLM is put together

nano-lm is a ~100M-parameter language model (and the *definitions* of 1B/2B siblings) written to mirror the
building blocks of today's large assistants (Llama 3, Qwen 3, SmolLM, and — in spirit — GPT/Claude-style chat models):

| Idea | Used in big LLMs | In nano-lm | Doc |
|---|---|---|---|
| Decoder-only transformer | ✔ | `model/transformer.py` | [05](05_transformer_block_and_model.md) |
| Byte-level BPE tokenizer | ✔ | `tokenizer/` | [01](01_tokenization.md) |
| Rotary position embeddings (RoPE) | ✔ | `model/rope.py` | [02](02_embeddings_and_rope.md) |
| Grouped-query attention (GQA) | ✔ | `model/attention.py` | [03](03_attention_gqa.md) |
| QK-norm | Qwen3, Gemma | `qk_norm=True` | [03](03_attention_gqa.md) |
| RMSNorm, pre-norm, no biases | ✔ | `model/norm.py` | [04](04_feedforward_swiglu_rmsnorm.md) |
| SwiGLU feed-forward | ✔ | `model/mlp.py` | [04](04_feedforward_swiglu_rmsnorm.md) |
| Tied input/output embeddings | small models | `tie_embeddings=True` | [05](05_transformer_block_and_model.md) |
| Pre-training → SFT | ✔ | `scripts/pretrain.py`, `scripts/sft.py` | [06](06_training_pretraining.md), [07](07_sft_chat_format_loss_masking.md) |
| Chat roles (system/user/assistant/tool) | ✔ | `chat/` | [07](07_sft_chat_format_loss_masking.md) |
| "Thinking" before answering | o1/R1/Qwen3/Claude | `<think>…</think>`, `/think` | [08](08_reasoning_thinking.md) |
| Tool calling + agent loop | ✔ | `tools/`, `agent/` | [09](09_tool_calling.md) |
| Sampling, streaming, host-side history compaction | ✔ | `inference/`, `agent/history.py` | [10](10_inference_sampling_streaming.md) |
| KV cache + prompt caching | ✔ | `model/kv_cache.py`, `inference/prompt_cache.py` | [11](11_kv_cache_and_prompt_caching.md) |
| Multi-GPU training, resumable runs | ✔ | `training/` | [12](12_distributed_training_kaggle_t4.md) |
| Sensible, honest answers from a tiny model + how to measure it | ✔ | `data/synthetic_qa.py`, `evaluation/` | [15](15_answer_quality.md) |

## The life of one request

```
 user text ──► chat template ──► tokenizer ──► token ids
                (roles, tools,       │
                 /think flag)        ▼
                          ┌── prompt cache lookup ──┐   reuse K/V of the longest known prefix
                          ▼                         │
                    PREFILL: run the model on the not-yet-cached prompt tokens  (parallel, fills the KV cache)
                          ▼
                    DECODE loop: logits → sample → token → feed back (1 token per forward, uses KV cache)
                          │
              token stream ──► state machine: <think> / answer / <tool_call>
                          │                      │
                  text deltas (streaming)        └─ tool call ► execute Python function ► `tool` message
                          ▼                                         │
                    final message  ◄────────── generate again ◄─────┘   (the agent loop)
```

## Repository map

```
src/nano_lm/
  config/      ModelConfig + presets (nano-tiny / 100m / 1b / 2b)
  model/       norm, rope, attention (GQA), mlp (SwiGLU), block, transformer, kv_cache, loading
  tokenizer/   byte-level BPE, special tokens, streaming-safe decoder
  chat/        Message / ToolCall types, chat template (render + parse)
  tools/       ToolRegistry, builtin tools (calculator…), demo tools
  inference/   sampling, prompt cache, engine (prefill/decode, thinking budget, loop guard)
  evaluation/  answer-quality suite: held-out questions, 'appropriate' vs 'correct' checks
  agent/       NanoAgent loop, host-side HistoryCompactor, stream + non-stream
  data/        dataset loaders, synthetic generators, packed storage, deterministic batchers
  training/    trainer, optimizer + LR schedule, checkpoints, distributed, Hugging Face sync
scripts/       CLI: train_tokenizer, prepare_*_data, pretrain, sft, evaluate, chat, hub_sync
notebooks/     Kaggle dataset, training, and GPU inference showcase notebooks
tests/         68 tests (shapes, KV-cache equivalence, resume bit-exactness, chat template, tools, agent…)
docs/          you are here
```

## Try the model

The [nano-lm-3 inference showcase notebook](../notebooks/nano-lm-3-inference-showcase.ipynb) is a runnable Kaggle GPU walkthrough of regular and streaming inference, thinking, tool calls, and multi-turn conversations. It has been run on Kaggle.

## Suggested reading order
1. This file → [05](05_transformer_block_and_model.md) (the whole model on one page).
2. Zoom in: [01](01_tokenization.md) → [02](02_embeddings_and_rope.md) → [03](03_attention_gqa.md) → [04](04_feedforward_swiglu_rmsnorm.md).
3. Training pipeline: [06](06_training_pretraining.md) → [07](07_sft_chat_format_loss_masking.md) → [08](08_reasoning_thinking.md).
4. How it is used: [10](10_inference_sampling_streaming.md) → [11](11_kv_cache_and_prompt_caching.md) → [09](09_tool_calling.md).
5. How it was trained on two T4s: [12](12_distributed_training_kaggle_t4.md), data: [13](13_datasets.md).
6. **How it is made to answer sensibly, and how that is measured: [15](15_answer_quality.md).**

## What is deliberately *not* here
Mixture-of-experts, sliding-window/linear attention, FlashAttention kernels, RLHF/DPO/GRPO, quantization,
speculative decoding, multi-modality. They matter in production but are outside the scope of this implementation. [14](14_glossary_and_next_steps.md)
lists possible extensions.

## Model sizes

| preset | params | layers | dim | heads (q/kv) | head_dim | FFN | context | use |
|---|---|---|---|---|---|---|---|---|
| `nano-tiny` | 4.8M | 4 | 128 | 4/2 | 32 | 352 | 512 | unit tests |
| `nano-mini` | ~2.5M | 5 | 192 | 6/2 | 32 | 512 | 1024 | **trains from scratch on a laptop CPU** (used for the answer-quality validation, [15](15_answer_quality.md)) |
| **`nano-100m`** | **100.1M** | 12 | 768 | 12/4 | 64 | 2048 | 2048 | **the model the Kaggle notebook trains** |
| `nano-1b` | 1038.7M | 16 | 2048 | 32/8 | 64 | 8192 | 2048 | architecture study (Llama-3.2-1B shape) |
| `nano-2b` | 2008.8M | 28 | 2560 | 20/4 | 128 | 6912 | 2048 | architecture study |

> **Why isn't the 1B/2B trained on Kaggle?** Plain arithmetic (full derivation in [12](12_distributed_training_kaggle_t4.md)):
> mixed-precision AdamW needs ≈16 bytes per parameter → 1B params ≈ 16 GB just for weights+gradients+optimizer,
> more than one 15 GB T4 holds; and two T4s would process only a few thousand tokens/s on it — a 12-hour session would see
> ~100M tokens, far too few for a useful 1B training run. The same *code* trains the larger presets on bigger hardware.
