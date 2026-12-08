# 15 · Answer quality: making a tiny model answer *appropriately*

**The goal.** Not a smart model. A *working* one: it answers what was asked, in the right shape, is honest when it does not
know, calls tools sensibly — and does **not** produce unrelated word salad. Facts may be wrong sometimes.

## Why tiny models produce gibberish (diagnosis)
| cause | what it looks like | fix in nano-lm |
|---|---|---|
| SFT data too hard (long, open-ended answers) | fluent, confident nonsense | `smol-smoltalk` (the sub-1B variant) + only compact conversations (`data/sources.py::iter_smol_smoltalk`) |
| nothing to anchor facts to | invented facts | a **knowledge base** of 466 hand-checked facts, each seen in many phrasings (`tools/knowledge.py`, `data/synthetic_qa.py`) |
| no "I don't know" training | confident answers about made-up things | `abstain` samples: invented countries/elements, unknowable questions → honest refusal |
| no tool or context to copy from | guessing | **grounded QA** (answer is in the prompt), `web_search` tool over the KB, calculator tool |
| memorising templates | right shape, wrong values; fails on new wording | random prefix/suffix decoration on every prompt + many base phrasings; eval uses *different* ones (`decorate()`) |
| decoding settings | repetition penalty corrupts digits/names; loops | temperature 0.2, penalty 1.0, **loop guard** stops "the capital of the capital of…" (`inference/engine.py::is_looping`) |
| thinking mode on a tiny model | rambling reasoning | default is `/no_think`; `/think` is for maths/puzzles, with computed column-arithmetic traces (`data/synthetic_reasoning.py`) |

## Two numbers, on purpose
`scripts.evaluate` scores every held-out question twice (`evaluation/checks.py`):
* **appropriate** — right *kind* of answer: on topic, finishes cleanly, yes/no questions start with yes/no, tool questions call the
  right tool, no loops/empty text. *"Accra is the capital of Argentina"* is appropriate (wrong fact). *"There are 30 seconds in a 3"*
  to a question about Pakistan is not.
* **correct** — the expected fact/number/tool arguments are exactly right.

"Held-out" = unseen **phrasings** and unseen **names/cities** (eval templates and names are disjoint from training; tested in
`tests/test_quality_data.py`). The checkers are validated too: over 16,000 generated samples every *gold* answer passes its own check.

Categories: `knowledge_qa`, `yes_no_and_logic`, `grounded_qa`, `honesty_idk`, `multi_turn_memory`, `exact_tasks`, `chat_and_safety`,
`tool_use`, `tool_multi_step`, `tool_judgement`, `reasoning_steps`.

## Final nano-100m run

The saved Kaggle notebook output records a completed run on **2× NVIDIA T4**: 300M pre-training tokens, followed by three SFT epochs over 221,234
training conversations. The final checkpoint, `sft/model_fp16.safetensors`, is in the private [Hugging Face model repository](https://huggingface.co/khaledeissa/nano-lm).

| Stage | Steps | Final training loss | Last validation loss |
|---|---:|---:|---:|
| Pre-training | 2,288 / 2,288 | 3.3312 | 3.2419 at step 2,250 |
| SFT | 20,739 / 20,739 | 0.6128 | 0.6421 at step 20,500 |

Validation loss is estimated over up to 20 batches. SFT loss covers assistant targets only and is not directly comparable to pre-training loss.

![nano-100m pre-training loss curve](results/nano_100m_pretraining_loss.png)

![nano-100m SFT loss curve](results/nano_100m_sft_loss.png)

## Held-out answer-quality suite

The notebook evaluated **570 generated held-out cases** with unseen question phrasings and names. “Appropriate” measures whether an answer is on-topic
and has the right form; “correct” checks the expected answer or tool arguments exactly. This is a project-specific generated suite, not a standard
public benchmark. The collected run metrics are also available as [JSON](results/nano_100m_eval.json).

| Category | n | Appropriate | Exactly correct |
|---|---:|---:|---:|
| chat_and_safety | 15 | 100.0% | 100.0% |
| exact_tasks | 45 | 82.2% | 60.0% |
| grounded_qa | 39 | 94.9% | 71.8% |
| honesty_idk | 14 | 100.0% | 100.0% |
| knowledge_qa | 104 | 89.4% | 74.0% |
| multi_turn_memory | 21 | 95.2% | 95.2% |
| multi_turn_switch | 32 | 56.2% | 46.9% |
| reasoning_steps | 120 | 95.8% | 84.2% |
| tool_judgement | 24 | 83.3% | 83.3% |
| tool_multi_step | 19 | 63.2% | 15.8% |
| tool_use | 107 | 93.5% | 84.1% |
| yes_no_and_logic | 30 | 63.3% | 63.3% |
| **Overall** | **570** | **87.7%** | **75.3%** |

The run clears the notebook’s target for overall appropriateness (≥85%), honesty and chat/safety (≥95%), and single-call tool-use appropriateness
(≥90%). The weakest areas are exact tool arguments in multi-step calls (15.8% correct), topic switches across turns (46.9%), and yes/no logic
(63.3%). Small category sample sizes make those percentages noisy.

Observed failures illustrate these limits: `9234 - 2205` was answered as `6129` instead of `7029`; a weather request for Lima and Oslo triggered a
call for Rome; and a multi-turn weather check for Cairo repeated the earlier Paris answer. The notebook smoke checks also showed correct calculator
and capital-of-Japan responses, but did not pass every prompt.

### GSM8K result and scoring caveat

The notebook reported **5.0% accuracy on the first 100 examples of the GSM8K test split**. This score is preliminary: `scripts/evaluate.py` only
extracts a number when the model’s final text contains the literal phrase `answer is`. Correct answers in other formats can be missed. Re-score with
a robust numeric-answer extractor before treating this as a benchmark result.

## Separate nano-mini baseline

An earlier **2.5M-parameter `nano-mini`** run from scratch on one CPU core scored 66% appropriate / 43% exactly correct on a different 240-case
held-out suite. It is a historical small-model baseline, not a result for `nano-100m` and not directly comparable to the 570-case suite above.

| nano-mini category | appropriate | correct |
|---|---:|---:|
| chat_and_safety | 100% | 100% |
| honesty_idk | 100% | 100% |
| tool_judgement | 83% | 83% |
| reasoning_steps | 80% | 40% |
| grounded_qa | 77% | 32% |
| multi_turn_memory | 75% | 75% |
| knowledge_qa | 64% | 45% |
| tool_use | 63% | 43% |
| tool_multi_step | 60% | 0% |
| exact_tasks | 53% | 21% |
| multi_turn_switch | 38% | 19% |
| yes_no_and_logic | 31% | 15% |
| **overall** | **66%** | **43%** |

The repository’s unit tests validate code paths such as tensor shapes, tokenizer/template behavior, tool safety, and exact checkpoint resume. They are
separate from the model-quality evaluation above; the Kaggle notebook run did not execute the unit-test suite.

## Reproduce the 100M evaluation

```bash
python -m scripts.evaluate \
  --checkpoint checkpoints/sft/model_fp16.safetensors \
  --tokenizer data/tokenizer.json \
  --n_skills 300 --n_tools 150 --n_reasoning 120 --gsm8k_n 100 \
  --out eval_results.json
```

The generated suite is deterministic for its configured seed. The notebook prints sample transcripts (✔ correct, ~ appropriate but wrong, ✘
inappropriate); inspect those examples as well as the aggregate percentages.

## Reproduce the toy run on a laptop CPU
```bash
python -m scripts.train_tokenizer --offline --vocab_size 3000 --chat_samples 40000 --out data/tokenizer.json
python -m scripts.prepare_sft_data --no_hf --tokenizer data/tokenizer.json --out_dir data/sft --max_len 1024 \
       --skills 40000 --synthetic_tools 14000 --tool_max_distractors 1 --synthetic_reasoning 8000
python -m scripts.sft --init_from none --model nano-mini --seq_len 1024 --data_dir data/sft --tokenizer data/tokenizer.json \
       --out_dir checkpoints/mini --micro_batch 16 --grad_accum 2 --max_steps 3000 --lr 3e-3 --warmup_steps 60
python -m scripts.evaluate --checkpoint checkpoints/mini/model_fp16.safetensors --tokenizer data/tokenizer.json
```
(My run used three phases on successively more diverse data versions, each continuing from the previous weights, so a single run of the above is
*similar*, not identical; expect the same ballpark, ~1 hour per 1,000 steps on one core.)
