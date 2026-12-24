# nano-lm

**nano-lm is a ~100M-parameter decoder-only language model with chat, reasoning, tool calling, and streaming generation.**

It includes a KV cache, prompt caching, and a multi-GPU training pipeline for **Kaggle's two T4 GPUs**. Checkpoints and model weights are hosted in the [khaledeissa/nano-lm Hugging Face repository](https://huggingface.co/khaledeissa/nano-lm).

For a fun, detailed walkthrough of how nano-lm works, read the [nano-lm blog](https://khaleddeissa.github.io/blogs/nano-lm/).

## What is inside

|                    |                                                                                                                                                                                                                |
| ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Architecture**   | decoder-only transformer · RMSNorm (pre-norm) · RoPE · **grouped-query attention** · **QK-norm** · SwiGLU · tied embeddings · no biases                                                                        |
| **Tokenizer**      | 32k byte-level BPE trained from scratch; single-token `<think>`, `<tool_call>`, `<\|im_start\|>`…; digits split individually                                                                                   |
| **Chat**           | roles **system · user · assistant (ai) · tool**, ChatML template, loss-masked SFT                                                                                                                              |
| **Reasoning**      | `/think` and `/no_think` modes, `<think>` blocks, thinking-token budget                                                                                                                                        |
| **Tools**          | function registry with auto-generated JSON schemas · parallel & sequential calls · error handling · agent loop                                                                                                 |
| **Inference**      | sampling (temperature, top-k, top-p, repetition penalty) · **streaming + non-streaming (one code path)** · **KV cache** · **prompt/prefix cache** · host-side history summaries for long CLI chats             |
| **Training**       | fp16 + GradScaler (T4-friendly) · DDP via `torchrun` · gradient accumulation · bit-exact resume · automatic Hugging Face checkpoint sync                                                                       |
| **Data**           | quality-filtered web text + Cosmopedia-v2 + FineMath (pre-train) · smol-smoltalk + a 466-fact knowledge base + grounded QA + honest "I don't know" + MetaMathQA/GSM8K + programmatic tool/reasoning data (SFT) |
| **Answer quality** | held-out evaluation suite scoring _appropriate_ (on-topic, right kind of answer) and _correct_ per category · accuracy-first decoding · loop guard · [docs/15](docs/15_answer_quality.md)                      |
| **Quality**        | 68 unit tests (KV-cache equivalence, exact resume, template round-trips, tool safety, agent state machine, every gold answer passes its own check…)                                                            |

### Model sizes

| preset          | params     | layers · dim · heads(q/kv) · FFN | role                                                                      |
| --------------- | ---------- | -------------------------------- | ------------------------------------------------------------------------- |
| `nano-tiny`     | 4.8M       | 4 · 128 · 4/2 · 352              | unit tests                                                                |
| `nano-mini`     | ~2.5M      | 5 · 192 · 6/2 · 512              | **trains from scratch on a laptop CPU** (used to validate answer quality) |
| **`nano-100m`** | **100.1M** | 12 · 768 · 12/4 · 2048           | **trained on Kaggle 2×T4**                                                |
| `nano-1b`       | 1.04B      | 16 · 2048 · 32/8 · 8192          | Llama-3.2-1B shape (architecture study)                                   |
| `nano-2b`       | 2.01B      | 28 · 2560 · 20/4 · 6912          | architecture study                                                        |

> **Honest note on 1B/2B.** The presets are fully implemented and tested (`python -m scripts.count_params`), but a 1B model needs
> ≈16 GB just for weights + gradients + Adam state (a T4 has 15 GB) and would see only ~100M tokens in a 12-hour Kaggle session —
> far too little training data for a 1B model. The notebook therefore trains `nano-100m`. The same code scales up on bigger hardware
> ([docs/12](docs/12_distributed_training_kaggle_t4.md) shows the arithmetic).
>
> The completed `nano-100m` run and its measured evaluation are summarized below. The smaller `nano-mini` baseline is documented separately in
> [docs/15](docs/15_answer_quality.md); its scores are not used as results for `nano-100m`.

## nano-100m training and evaluation results

The Kaggle run completed pre-training (300M tokens) and all three SFT epochs on 2× NVIDIA T4 GPUs. The curves below are from the final notebook run;
the full evaluation breakdown and scoring caveats are in [docs/15](docs/15_answer_quality.md).
The recorded metrics are also available as [JSON](docs/results/nano_100m_eval.json).

| Stage        |                         Completed | Final train loss |  Last validation loss |
| ------------ | --------------------------------: | ---------------: | --------------------: |
| Pre-training | 2,288 / 2,288 steps · 300M tokens |           3.3312 |  3.2419 at step 2,250 |
| SFT          |  20,739 / 20,739 steps · 3 epochs |           0.6128 | 0.6421 at step 20,500 |

Validation losses are estimates over up to 20 batches. SFT loss is computed only on assistant targets, so its values are not directly comparable to pre-training loss.

### Trained weights on Hugging Face

The completed model is hosted in the [khaledeissa/nano-lm Hugging Face repository](https://huggingface.co/khaledeissa/nano-lm). This private repository contains the final SFT FP16 inference checkpoint at `sft/model_fp16.safetensors`, full-precision and resumable training checkpoints, pre-training checkpoints, and `tokenizer.json`. You need repository access and a Hugging Face token to download its files. See [Inference](docs/huggingface_model_card.md#inference) for Python SDK instructions.

### Pre-training loss

![nano-100m pre-training training and validation loss](docs/results/nano_100m_pretraining_loss.png)

### SFT loss

![nano-100m SFT training and validation loss](docs/results/nano_100m_sft_loss.png)

On the generated held-out quality suite, the model scored **87.7% appropriate** and **75.3% exactly correct** across 570 cases. The current evaluation
script reported **5% accuracy on the first 100 GSM8K test examples**; its answer parser only recognizes answers containing “answer is”, so treat that
GSM8K figure as preliminary. See [the full results and limitations](docs/15_answer_quality.md).

## Quick start (no GPU needed)

```bash
git clone https://github.com/khaleddeissa/nano-lm.git && cd nano-lm
pip install -e ".[dev]"
pytest -q                          # 68 tests, ~20 s on CPU
python -m scripts.count_params     # all presets
```

Train a small model from scratch on your laptop CPU (no GPU, no downloads, ~1 h per 1,000 steps) and score it on held-out questions:

```bash
python -m scripts.train_tokenizer --offline --vocab_size 3000 --chat_samples 40000 --out data/tokenizer.json
python -m scripts.prepare_sft_data --no_hf --tokenizer data/tokenizer.json --out_dir data/sft --max_len 1024 \
       --skills 40000 --synthetic_tools 14000 --tool_max_distractors 1 --synthetic_reasoning 8000
python -m scripts.sft --init_from none --model nano-mini --seq_len 1024 --data_dir data/sft --tokenizer data/tokenizer.json \
       --out_dir checkpoints/mini --micro_batch 16 --grad_accum 2 --max_steps 3000 --lr 3e-3 --warmup_steps 60
python -m scripts.evaluate --checkpoint checkpoints/mini/model_fp16.safetensors --tokenizer data/tokenizer.json
```

(The full pipeline — web pre-training + SFT on 2×T4 — is the two Kaggle notebooks.)

## Train it on Kaggle (2× T4) — three steps

1. **[`notebooks/nano-lm-1-dataset.ipynb`](notebooks/nano-lm-1-dataset.ipynb)** (CPU, internet on): trains the tokenizer, streams & tokenizes ~300M pre-training tokens,
   builds the SFT corpus, and publishes everything as a Kaggle Dataset.
2. **[`notebooks/nano-lm-2-training.ipynb`](notebooks/nano-lm-2-training.ipynb)** (accelerator **GPU T4 x2**, internet on, attach the dataset): pre-training → SFT → tests.
   Checkpoints go to your Hugging Face repo as it trains; if the 12-hour session ends, run the same cell in a new session and it
   **resumes exactly** from the Hub.
3. Chat with it locally:
   ```bash
   python -m scripts.hub_sync download --repo khaledeissa/nano-lm --stage sft --fp16 --out artifacts
   python -m scripts.chat --checkpoint artifacts/sft/model_fp16.safetensors --tokenizer artifacts/tokenizer.json
   ```

For full setup instructions and details on dataset preparation, training settings, checkpoint syncing, and evaluation, see the linked notebooks above.

To explore the trained model interactively on Kaggle, use the [nano-lm-3 inference showcase](notebooks/nano-lm-3-inference-showcase.ipynb). It demonstrates standard and streaming inference, thinking, tool calling, and multi-turn chat on a GPU. The notebook has been run on Kaggle.

Secrets are read from Kaggle Secrets (`HF_TOKEN`, `KAGGLE_USERNAME`, `KAGGLE_KEY`, optional `GITHUB_TOKEN`) or typed in with `getpass`.
Set `HF_REPO_ID` (and the GitHub repo URL) at the top of the notebooks.

## Use it as a library

```python
from nano_lm import (AgentInput, Message, NanoAgent, NanoEngine, SamplingParams, ToolRegistry, demo_registry)

engine = NanoEngine.from_checkpoint("artifacts/sft/model_fp16.safetensors", "artifacts/tokenizer.json")
agent  = NanoAgent(engine, demo_registry())        # tools; None = plain chatbot

# non-streaming (thinking is off by default; pass thinking=True for multi-step maths)
out = agent.run(AgentInput([Message.user("What is 1234 * 56?")]))
print(out.message.content, out.usage)              # usage includes cached_tokens and reasoning_tokens

# streaming: thinking / text / tool_call / tool_result events
for ev in agent.run_stream(AgentInput([Message.user("What's the weather in Paris?")], thinking=False)):
    if ev.type == "text": print(ev.text, end="", flush=True)

# your own tool
registry = ToolRegistry()
@registry.tool()
def roll_dice(sides: int = 6) -> int:
    """Roll a die.

    Args:
        sides: Number of sides.
    """
    import random; return random.randint(1, sides)
```

More: `examples/quickstart.py`, `examples/custom_tool.py`, interactive `python -m scripts.chat`.

The interactive CLI compacts older conversation turns into a short in-memory summary when needed; use `/memory` to inspect it and `/reset` to clear it. The summary is generated internally and is not a registered tool. See [history compaction](docs/10_inference_sampling_streaming.md#host-side-history-compaction) for library usage and options.

### Enable live web search

Install the optional search dependency, then use `web_search_registry()` to give an agent the live `web_search` tool:

```bash
pip install -e ".[search]"
```

```python
from nano_lm.tools import web_search_registry

registry = web_search_registry()
agent = NanoAgent(engine, registry)
```

The existing `demo_registry()` keeps its deterministic, offline search tool for demos and evaluation.

## Project layout

```
nano-lm/
├── src/nano_lm/
│   ├── config/      model hyper-parameters + presets
│   ├── model/       RMSNorm · RoPE · GQA attention · SwiGLU · block · transformer · KV cache · loading
│   ├── tokenizer/   byte-level BPE + special tokens + streaming decoder
│   ├── chat/        Message/ToolCall · chat template (render + parse)
│   ├── tools/       registry · builtin tools · demo tools
│   ├── inference/   sampling · prompt cache · engine (+ loop guard)
│   ├── evaluation/  answer-quality suite (appropriate vs correct, held-out)
│   ├── agent/       NanoAgent (stream + non-stream) · host-side HistoryCompactor · AgentInput/Output/Event
│   ├── data/        sources · synthetic generators · packed storage · batchers
│   ├── training/    trainer · optimizer/LR · checkpoints · distributed · Hub sync
│   └── utils/
├── scripts/         train_tokenizer · prepare_*_data · pretrain · sft · evaluate · chat · hub_sync · count_params
├── notebooks/       nano-lm-1-dataset.ipynb · nano-lm-2-training.ipynb · nano-lm-3-inference-showcase.ipynb
├── examples/        quickstart · custom_tool
├── tests/           68 tests
└── docs/            technical docs, measured results, charts, and a copy-ready Hugging Face model card
```

## Documentation

Start with **[docs/00_overview.md](docs/00_overview.md)**.

| #   | topic                                                                     |                                                                                         |
| --- | ------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| 01  | [Tokenization](docs/01_tokenization.md)                                   | BPE, byte-level, special tokens, streaming-safe decoding                                |
| 02  | [Embeddings & RoPE](docs/02_embeddings_and_rope.md)                       | tied embeddings, rotary positions                                                       |
| 03  | [Attention, GQA, QK-norm](docs/03_attention_gqa.md)                       | masks, KV-heads, memory table                                                           |
| 04  | [SwiGLU, RMSNorm, residuals](docs/04_feedforward_swiglu_rmsnorm.md)       | the rest of the block                                                                   |
| 05  | [The whole model](docs/05_transformer_block_and_model.md)                 | shapes, parameter count, init, loss                                                     |
| 06  | [Pre-training](docs/06_training_pretraining.md)                           | data pipeline, AdamW, schedule, fp16, exact resume                                      |
| 07  | [SFT, chat format, loss masking](docs/07_sft_chat_format_loss_masking.md) | roles, template, what gets trained                                                      |
| 08  | [Thinking / reasoning](docs/08_reasoning_thinking.md)                     | `<think>`, modes, budget, honest limits                                                 |
| 09  | [Tool calling & the agent loop](docs/09_tool_calling.md)                  | protocol, registry, safety, training data                                               |
| 10  | [Inference, sampling, streaming](docs/10_inference_sampling_streaming.md) | prefill vs decode, state machine                                                        |
| 11  | [KV cache & prompt caching](docs/11_kv_cache_and_prompt_caching.md)       | incl. a measured 34× prefill speed-up                                                   |
| 12  | [Distributed training on 2×T4](docs/12_distributed_training_kaggle_t4.md) | DDP, memory math, sessions, Hub                                                         |
| 13  | [Datasets](docs/13_datasets.md)                                           | what, why, filters, contamination                                                       |
| 14  | [Glossary & next steps](docs/14_glossary_and_next_steps.md)               | 14 ideas for extending the project                                                      |
| 15  | [Answer quality](docs/15_answer_quality.md)                               | why tiny models babble, how nano-lm prevents it, the evaluation suite, measured results |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, tests, notebook-output guidance, and pull request expectations.

## Credits

Design follows the public recipes of Llama 3, Qwen 3, SmolLM2 and nanoGPT. Datasets: FineWeb, Cosmopedia, FineMath, SmolTalk
(Hugging Face), MetaMathQA, GSM8K — check each dataset card for its license.

Licensed under Apache-2.0. See [LICENSE](LICENSE).
