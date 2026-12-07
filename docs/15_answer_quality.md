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

## Measured results (read the scope!)
Validated on **`nano-mini` (2.5M parameters), trained from scratch on one CPU core** in this repo's sandbox: ~4,300 optimizer steps in three
phases (≈ 45M tokens), **no web pretraining**, offline synthetic SFT data only. Held-out suite, n = 240
(`docs/results/nano_mini_cpu_eval.json`; categories have only 5–50 questions, so treat each number as ±10 points):

| category | appropriate | correct |
|---|---|---|
| chat_and_safety | 100% | 100% |
| honesty_idk (made-up names, unknowables) | 100% | 100% |
| tool_judgement (when *not* to call) | 83% | 83% |
| reasoning_steps | 80% | 40% |
| grounded_qa | 77% | 32% |
| multi_turn_memory | 75% | 75% |
| knowledge_qa | 64% | 45% |
| tool_use (single call) | 63% | 43% |
| tool_multi_step | 60% | 0% |
| exact_tasks (letters, parity, sums…) | 53% | 21% |
| multi_turn_switch (long chats that change topic) | 38% | 19% |
| yes_no_and_logic | 31% | 15% |
| **overall** | **66%** | **43%** |

An earlier checkpoint on a *different, smaller* suite scored 73% / 48% — the gap is mostly the harder new `multi_turn_switch` category and sampling
noise, not a regression you should read anything into. Learning curve of *correct*: 16% → 32% → 43–48% over training.

**Live transcript of the final toy model** (new default decoding; `h` = one growing conversation, no tools for the first block):
```
you> Hello!                              nano> Hello! I'm Nano. How can I help you today?
you> What is the capital of Japan?       nano> Tokyo is the capital of Japan.
you> And Italy?                          nano> Rome is the capital of Italy.
you> What is the capital of Zorbania?    nano> I'm not familiar with a country called Zorbania, so I can't tell you its capital.
you> Is a penguin a bird?                nano> Yes, a penguin is a bird.
you> My name is Rami.                    nano> Red is a bird.                       <-- inappropriate
you> How many sides does a hexagon have? nano> A hexagon has 6 sides.
you> What's my name?                     nano> Your name is Ali.                    <-- wrong
with tools:
you> What is 345 * 12?                   nano> The answer is 4140.   [calculator({'expression': '345*12'})]   <-- correct
you> What's the weather in Paris?        nano> The answer is in Paris right now: sale price is xanderroz question directly.   <-- gibberish
you> Who invented the telephone?         nano> Alexander Graham Bell is credited with in Europe.                 <-- right name, garbled tail
```
An *earlier* checkpoint of the same model derailed completely in this conversation (answering every question with a capital city). That was a data
problem — it had only seen 1–2-turn chats — and is why `conv_mixed` / `conv_memory_far` (3–5 unrelated questions per chat) and the
`multi_turn_switch` evaluation category exist now.

**What this does and does not show.**
* ✔ The data + loss masking + template + agent + tool + evaluation chain works end to end. A 2.5M-parameter model on one CPU already: greets,
  answers basic factual questions in complete sentences, declines made-up questions, tracks a topic across turns, calls the calculator with
  correct arguments.
* ✘ It is **not reliably good**. About a third of replies are off-topic or garbled, name recall across unrelated turns is weak, and several
  categories are below 50% correct. Capacity (2.5M parameters, ~45M training tokens) is the limit; more data variety fixed *specific* failures
  but cannot make a model this small robust.
* ✘ It is **not a measurement of the 100M model trained on Kaggle** (40× the parameters, ~100× the compute, real web pretraining, ~215k SFT
  samples). I expect that model to be clearly better — but that is an expectation, not a result. **Run the evaluation after training** and
  judge by the table above.

## Your quality gate after Kaggle training
```bash
python -m scripts.evaluate --checkpoint checkpoints/sft/model_fp16.safetensors --tokenizer data/tokenizer.json
```
The notebook runs it for you and prints sample transcripts (✔ correct, ~ appropriate but wrong, ✘ inappropriate). Suggested bar for "it works":
overall *appropriate* ≥ 85%, `honesty_idk` and `chat_and_safety` ≥ 95%, `tool_use` appropriate ≥ 90%.
If a category is low:
| symptom | try |
|---|---|
| everything low, loss high | pre-training under-trained: raise `TOTAL_TOKENS`; check `val_loss` (< 4.0 is healthy) |
| right template, wrong values (copying) | more SFT epochs (`SFT_EPOCHS=4`), more `--skills`/`--synthetic_tools`; greedy decoding for tools |
| gibberish on open chat | raise `--skills`, lower `--smol_smoltalk`; keep temperature ≤ 0.3 |
| wrong tool / bad JSON | more `--synthetic_tools`, fewer distractor tools (`--tool_max_distractors 1`) |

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
