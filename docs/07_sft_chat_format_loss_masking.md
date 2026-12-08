# 07 · Supervised fine-tuning, chat format and loss masking

Code: `chat/template.py`, `chat/messages.py`, `data/batching.py` (`SFTBatcher`), `scripts/sft.py`.

A pre-trained model *continues text*. Ask "What is the capital of France?" and it may continue with three more quiz questions.
**SFT** continues training on example conversations so that "assistant turn" becomes the natural continuation.

## Roles and messages
`Message(role, content, reasoning, tool_calls, name)` with roles **system · user · assistant · tool**
(aliases accepted: `ai`, `human`, `gpt`, `function`).

## The chat template (ChatML, as in GPT / Qwen)
```
<|im_start|>system
You are Nano, a small, helpful and honest assistant. ...

/think<|im_end|>
<|im_start|>user
What is 6 times 7?<|im_end|>
<|im_start|>assistant
<think>
6 × 7 = 42.
</think>

6 times 7 is 42.<|im_end|>
```
* `<|im_start|>role\n … <|im_end|>\n` frames every message. `<|im_end|>` is also the **stop token**.
* The system message carries instructions, the tool list ([09](09_tool_calling.md)) and the mode flag `/think` or `/no_think`
  ([08](08_reasoning_thinking.md)).
* In `/no_think` mode every assistant turn is *prefilled* with an empty `<think>\n\n</think>\n\n` that belongs to the prompt, so the
  model never has to "decide" to skip thinking.

## Loss masking: learn the answers, not the questions
We split the rendered conversation into segments `(text, trainable)`:

```
<|im_start|>system…<|im_end|>\n   <|im_start|>user…<|im_end|>\n   <|im_start|>assistant\n   [ <think>…</think> answer ] <|im_end|>  \n
        masked (−100)                    masked                       masked                      TRAINED          TRAINED  masked
```
Only assistant output *and its closing `<|im_end|>`* get a loss. Reasons:
* We don't want the model to learn to *write user questions* or to memorise system prompts.
* Training on `<|im_end|>` is how it learns **to stop**.
* **Tool results are masked too** — they come from the environment, not the model (`tests/test_chat.py` asserts this).

Because the same `render_segments` function builds both training samples and inference prompts, the prompt token ids are
*exactly* a prefix of the training token ids (tested), so train-time and test-time see identical text.

## Never truncate, drop
A sample longer than the window would be cut before its `<|im_end|>`, training the model on examples where answers never end.
`prepare_sft_data` **drops** such samples (and reports how many per source).

## Batching
* Samples have very different lengths. `SFTBatcher` shuffles, then sorts by length inside windows of `50 × batch` and shuffles
  the batches: little padding, still random.
* Padding tokens get label −100.
* Like pre-training, batches are a pure function of `(step, micro_step, rank)`, so SFT resumes exactly.

## The data mix (see [13](13_datasets.md))
| part | ≈ samples | teaches |
|---|---|---|
| smol-smoltalk (compact conversations) | 60k | answering, following instructions |
| skills (knowledge base, grounded QA, honesty, memory, exact tasks) | 90k | *accurate, on-topic, honest* answers ([15](15_answer_quality.md)) |
| MetaMathQA + GSM8K-train → `<think>` | ~22k | step-by-step reasoning |
| synthetic reasoning (computed) | 20k | puzzles, column arithmetic, dates, counting letters |
| synthetic tool use (computed) | 30k | calling tools correctly, using results |
| identity | 1k | who "Nano" is, honest about being tiny |

**Distractor tools:** 12% of plain chats get unrelated tool definitions in the system prompt, so the model learns that *having*
tools does not mean *using* them.

## Hyper-parameters
LR 2e-4 (lower than pre-training: we are adjusting, not building), 3 epochs, 100 warm-up steps, no weight decay, global batch
2 × 2 GPUs × 8 = 32 conversations. SFT on a model this small mostly teaches **format and behaviour**; knowledge comes from
pre-training.

## Recorded nano-100m run

The Kaggle run completed **20,739 optimizer steps** (three epochs over 221,234 training conversations). Final training loss was **0.6128**;
the last recorded validation loss was **0.6421 at step 20,500**. Validation uses up to 20 batches. Because only assistant targets contribute to
SFT loss, these values should not be compared directly with pre-training loss.

![nano-100m SFT training and validation loss](results/nano_100m_sft_loss.png)
