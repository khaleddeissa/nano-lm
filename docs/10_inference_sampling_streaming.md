# 10 · Inference: generation, sampling, streaming

Code: `inference/engine.py`, `inference/sampling.py`, `agent/agent.py`, `tokenizer/tokenizer.py` (`StreamDecoder`).

## Autoregressive generation
The model outputs a probability distribution over the next token. To write text: sample one token, append it, run the model
again, repeat until a stop token (`<|im_end|>`) or the length limit. Two phases:

| phase | input | what happens | cost |
|---|---|---|---|
| **prefill** | the whole prompt (hundreds–thousands of tokens) | all positions in parallel; fills the KV cache | compute-bound, fast per token |
| **decode** | 1 new token | read the whole KV cache, produce next logits | memory-bound, slow per token |

Why the split matters: user-perceived latency = *time to first token* (prefill) + *tokens × decode time*.
Prompt caching ([11](11_kv_cache_and_prompt_caching.md)) attacks prefill.

## Turning logits into a token (`sample_token`)
1. **Banned ids:** `<|pad|>` and reserved tokens get −∞ (the model must never emit them).
2. **Repetition penalty** (optional, default **1.0 = off**): divides positive / multiplies negative logits of recently generated tokens.
   It is off because it also penalises *legitimately repeated* digits and names (`1234 × 56 = 69104`). Loops are handled by the engine's **loop guard**
   instead: if the last tokens are one short pattern repeated 4+ times (8+ for 1–2 token patterns) generation stops with `finish_reason="repetition"`.
3. **Temperature** `T`: `logits / T`. T→0 is greedy (argmax); T = 1 samples the model's real distribution; T > 1 is more random.
4. **Top-k** (50): keep only the k most likely tokens.
5. **Top-p / nucleus** (0.9): keep the smallest set of tokens whose probability sums to ≥ p.
6. Sample from the renormalised distribution (`torch.multinomial`; `seed` makes it reproducible).

Defaults are accuracy-first for a tiny model: temperature **0.2**, top-k 40, top-p 0.9. Use `temperature=0` for tool calling/maths; 0.6–0.8 only for creative text.
`AgentInput.thinking` defaults to **False** (`/no_think`); turn it on for multi-step maths and puzzles.

## The engine (`NanoEngine.stream_tokens`)
```
1. prompt-cache lookup → restore K/V for the longest cached prefix (always recompute ≥ 1 token for fresh logits)
2. prefill the remaining prompt in chunks of 512
3. loop up to max_new_tokens:
       token = forced token (thinking budget) or sample(logits)
       stop if <|im_end|> or <|endoftext|>        → finish_reason "stop"
       yield token; feed it back with the KV cache
4. finally: store (prompt + generated) K/V in the prompt cache
```
`GenerationStats` reports prompt/cached/completion tokens, prefill and decode seconds, finish reason, whether thinking was cut.
The prompt must leave ≥ 16 tokens of room in the 2048 window or the engine raises `ContextLengthExceeded` (it never silently
returns an empty answer — a bug the evaluation harness caught during development).

## Streaming vs non-streaming — one code path
`stream_tokens` yields tokens as they are produced. `generate()` simply collects them; `NanoAgent.run()` simply consumes
`NanoAgent.run_stream()`. Two modes, **one implementation**, so they cannot drift apart (`test_stream_equals_generate`).

## The streaming state machine (`NanoAgent._stream_round`)
The raw token stream contains control tokens. By watching token **ids** (not text) the agent routes content:

```
state = answer            (a /no_think prompt already contains the empty think block)
<think>      → state = thinking     ─ text deltas → AgentEvent("thinking")
</think>     → state = answer       ─ text deltas → AgentEvent("text")
<tool_call>  → state = tool_call    ─ text buffered
</tool_call> → parse JSON → AgentEvent("tool_call"); state = answer
```
Events: `thinking`, `text`, `tool_call`, `tool_result`, `done` (carries the final `AgentOutput` with usage).
Leading whitespace of each segment (the `\n` after `<think>`) is stripped so deltas start cleanly.
Text deltas go through `StreamDecoder` so a multi-byte character is never printed half-way.

## Host-side history compaction

The model context is 2,048 tokens. `NanoAgent` alone handles overflow by dropping the oldest turns while preserving the system message.
The interactive CLI uses `HistoryCompactor` before each request: when needed, it summarizes older complete turns with the loaded model,
keeps the newest turns verbatim where possible, and includes a bounded memory note in the next prompt. Summarization is an internal host
operation and is never registered in `ToolRegistry`. The summary is approximate; recent turns remain verbatim, and the current process
keeps the summary only in memory.

The CLI enables this by default. `/memory` displays the note; `/reset` clears both chat history and the note. Use
`--no_history_summary` to return to simple oldest-turn dropping, `--keep_recent_turns` to change how many recent complete turns are
protected, and `--history_summary_tokens` to set the memory-note limit.

Library callers can reuse a `HistoryCompactor` instance across turns:

```python
from nano_lm import AgentInput, HistoryCompactor, Message, NanoAgent, NanoEngine, SamplingParams, demo_registry

engine = NanoEngine.from_checkpoint("artifacts/sft/model_fp16.safetensors", "artifacts/tokenizer.json")
registry = demo_registry()
agent = NanoAgent(engine, registry)
sampling = SamplingParams(max_new_tokens=256)
memory = HistoryCompactor(engine, keep_recent_turns=4, max_summary_tokens=128)
history = [Message.system("You are a helpful assistant.")]

history.append(Message.user("My name is Sam and I prefer concise answers."))
context = memory.prepare(history, tools=registry, thinking=False, max_new_tokens=256)
out = agent.run(AgentInput(context, thinking=False, sampling=sampling))
history.extend(out.new_messages)

# Reuse the same `memory` and `history` lists for later turns.
print(memory.summary)  # or call memory.reset() with history reset for a new chat
```

Compaction runs only when the prompt approaches the context budget. It uses the same model for a short internal summary pass, so it adds
latency only when older turns need to be compacted. The summary can omit or distort details; use it for conversational continuity, not as
a record of truth.

```python
for ev in agent.run_stream(AgentInput([Message.user("What is 17 * 23?")])):
    if ev.type == "thinking": print(ev.text, end="")     # e.g. dim grey in a UI
    elif ev.type == "text":   print(ev.text, end="")
    elif ev.type == "tool_call": print("→", ev.tool_call)
```

## Try it on Kaggle

Run the [nano-lm-3 inference showcase notebook](../notebooks/nano-lm-3-inference-showcase.ipynb) to try ordinary inference, token-by-token streaming, thinking, tool calling, and multi-turn chat with GPU acceleration. The notebook has been run on Kaggle.

## Practical notes
* On GPU the engine runs the model in **fp16**; on CPU in fp32. (`rope` tables stay fp32, norms compute in fp32.)
* Generation is single-sequence (batch 1). Production servers batch many requests ("continuous batching") — see possible extensions in [14](14_glossary_and_next_steps.md).
* Measured on CPU (1 core, nano-100m, random weights): ≈ 39 ms per decoded token.
