# 13 · Datasets: what, why, and how they are used

Built by **notebook 1** (`scripts/train_tokenizer.py`, `prepare_pretrain_data.py`, `prepare_sft_data.py`).
**Always check each dataset card for its license** before redistributing models/data.

## Pre-training text (~300M tokens, streamed — nothing is downloaded in full)
| source (HF id → config) | share | why |
|---|---|---|
| `HuggingFaceTB/smollm-corpus` → **`fineweb-edu-dedup`** | 60% | deduplicated web pages selected by a quality classifier; provides cleaner text than an unfiltered web crawl. |
| `HuggingFaceTB/smollm-corpus` → **`cosmopedia-v2`** | 30% | synthetic textbooks, stories and how-tos written by a large LLM: clean, explanatory, consistent — ideal for a model that must *explain* things. Used to train SmolLM. |
| `HuggingFaceTB/finemath` → **`finemath-4plus`** | 10% | maths pages with worked solutions; the seed for arithmetic and step-by-step reasoning. |

The three are interleaved randomly by weight, each document gets `<|endoftext|>`, and 1 in 400 documents is held out for validation.
If a source cannot be loaded the script prints a warning and continues without it.

## SFT conversations (≈ 215k; the *why* is in [15](15_answer_quality.md))
| source | amount | role |
|---|---|---|
| `HuggingFaceTB/smol-smoltalk` (60k, compact conversations only) | 60k | general chat. This is SmolTalk's variant made for sub-1B models (SmolLM2-135M/360M-Instruct) — shorter, simpler answers a tiny model can really produce. We further keep only conversations ≤ 2,500 characters with replies ≤ 1,000. |
| **skills** (`data/synthetic_qa.py` over `tools/knowledge.py`) | 90k | 466-fact knowledge base in many phrasings, yes/no checks, odd-one-out, grounded QA, multi-turn memory/follow-ups, honest "I don't know", greetings/refusals, letter/number tasks |
| `meta-math/MetaMathQA` | 15k | step-by-step maths → `<think>` traces |
| `openai/gsm8k` (train split only) | 7.4k | human-written grade-school solutions → `<think>` |
| synthetic reasoning (`data/synthetic_reasoning.py`) | 20k | computed puzzles + column addition/subtraction and partial-product multiplication traces (see [08](08_reasoning_thinking.md)) |
| synthetic tool use (`data/synthetic_tools.py`) | 30k | tool calling (see [09](09_tool_calling.md)) |
| identity (`data/identity.py`) | 1k | "I'm Nano, a small model…" honest self-description |

Filters: roles must alternate `[system] user assistant …` and end with the assistant; empty messages and any text that already
contains our control markers (`<|im_`, `<think>`, `<tool_call>`…) are dropped (prevents *prompt injection into the training data*);
samples over 2048 tokens are dropped, never truncated ([07](07_sft_chat_format_loss_masking.md)).

## Why synthetic data for tools and puzzles?
Public function-calling datasets are single-turn, in assorted formats, and mostly lack *tool results* and *final answers*.
For a 100M model, **every example must be exactly right and exactly in our format**. Code can guarantee that: results come from
the real tool functions; reasoning steps are computed, not hallucinated. The price is lower diversity — mitigated by many
phrasings, 11 tools, random distractor tools and system prompts. Real-data supplements (e.g. Hermes function-calling, xLAM) are the
natural upgrade; convert them with a function that returns `Conversation` objects and add it to `build_sft_conversations`.

## Contamination
* GSM8K *test* is never trained on; MetaMathQA augments the GSM8K/MATH *train* sets. `scripts.evaluate` uses GSM8K test.
* Held-out tool evaluation uses a different generator seed (12345) than training (0).

## Output files (what the Kaggle dataset contains)
```
tokenizer.json, tokenizer_meta.json
pretrain/train.bin  val.bin  meta.json          flat uint16 token ids  (+ token counts per source, fingerprints)
sft/train/{tokens.bin, mask.bin, offsets.npy}   uint16 ids, uint8 loss mask, sample boundaries
sft/eval/…   sft/meta.json  sft/samples.txt     samples.txt = one rendered example per source, to eyeball
```

## Using your own data
* Pre-training: add an entry to `PRETRAIN_SOURCES` (`path`, `name`, `weight`) in `data/sources.py`.
* SFT: write a generator yielding `Conversation(messages, tools, thinking, source)` and chain it in `data/builders.py`.
* Always open `sft/samples.txt` afterwards. Reading 20 rendered samples catches more bugs than any metric.
