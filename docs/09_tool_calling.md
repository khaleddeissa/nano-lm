# 09 · Tool calling and the agent loop

Code: `tools/registry.py`, `tools/builtin.py`, `tools/demo.py`, `chat/template.py`, `agent/agent.py`,
`data/synthetic_tools.py`.

A language model can only emit text. **Tool calling** is a protocol that lets that text trigger real code and consume its result:

```
 user ─► "What is 1234 × 56?"
 model ─► <tool_call>{"name": "calculator", "arguments": {"expression": "1234*56"}}</tool_call>
 host  ─► runs calculator("1234*56") = 69104        ← real Python, outside the model
 tool  ─► {"name": "calculator", "result": 69104}    (a message with role "tool")
 model ─► "1234 × 56 = 69104."
```
The model never executes anything: it *requests*, your program *executes*, then the model continues with the result in context.

## 1. Declaring tools
```python
registry = ToolRegistry()

@registry.tool()
def roll_dice(sides: int = 6) -> int:
    """Roll a die and return the result.

    Args:
        sides: Number of sides on the die.
    """
```
`schema_from_function` turns type hints + docstring into a JSON schema (the same shape as OpenAI/Anthropic tool definitions):
```json
{"type":"function","function":{"name":"roll_dice","description":"Roll a die and return the result.",
 "parameters":{"type":"object","properties":{"sides":{"type":"integer","description":"Number of sides on the die."}},"required":[]}}}
```

## 2. Telling the model (the system prompt)
The schemas are rendered one-per-line inside `<tools></tools>` in the system message, followed by the call format
(`chat/template.py::build_system_text`). The Hermes/Qwen convention — a model trained on it sees a familiar layout.
Because this block is long and **identical across requests**, it is the perfect target for the prompt cache ([11](11_kv_cache_and_prompt_caching.md)).

## 3. The model's side
An assistant turn may contain text and **one or more** `<tool_call>` blocks (parallel calls):
```
<think>…</think>

<tool_call>
{"name": "get_weather", "arguments": {"city": "Paris"}}
</tool_call>
<tool_call>
{"name": "get_weather", "arguments": {"city": "Cairo"}}
</tool_call><|im_end|>
```
`<tool_call>`/`</tool_call>` are single special tokens, so the streaming parser detects them exactly.

## 4. The host's side: the agent loop (`NanoAgent.run_stream`)
```
repeat up to max_tool_rounds + 1 times:
    prompt = chat template(messages + tool schemas)
    generate  ─► assistant message (reasoning / text / tool_calls)
    if no tool_calls: stop
    for each call: result = registry.execute(call)   → append {"role": "tool", "content": result}
```
* Results are returned in call order (the JSON also carries the tool `name`).
* Errors never crash the loop: unknown tool, bad arguments or an exception inside the tool become
  `{"name": ..., "error": "ZeroDivisionError: division by zero"}` which the model reads and explains (trained: `tool_error` scenario).
* **Malformed JSON** from the model is recorded in `AgentOutput.warnings`, not executed.
* `max_tool_rounds` (default 4) stops infinite tool loops → `finish_reason = "max_tool_rounds"`.
* `NanoAgent` by itself drops the oldest turns when context overflows, keeping the system message. The interactive CLI adds
  `HistoryCompactor`, which summarizes older complete turns before dropping them; it is host-side code, not a registered tool.
  If even the compacted prompt cannot fit, the engine raises `ContextLengthExceeded` (offer fewer tools or shorten the current turn).

## 5. Safety notes
* `calculator` parses the expression with `ast` and allows only numbers and `+ − × ÷ // % **` (exponent ≤ 100). It never calls `eval`.
  `tests/test_tools.py` throws `__import__('os')…`, `2**1000`, `abs(-1)` at it.
* Treat every model-generated argument as **untrusted input**. A tool that deletes files or sends email needs validation and
  usually a human confirmation step.

## 6. Included tools
| module | tools |
|---|---|
| `tools/builtin.py` (real) | `calculator`, `unit_converter` (length/mass/volume/temperature), `get_current_time` (IANA zones) |
| `tools/demo.py` (fake but deterministic, no internet) | `get_weather`, `web_search` (IDF-ranked search over the 466-fact knowledge base, returns the top 3 snippets), `convert_currency`, `calculate_bmi`, `calculate_tip`, `days_between_dates`, `set_timer`, `create_reminder` |

## 7. How the model learns it (`data/synthetic_tools.py`)
30,000 generated conversations over 16 scenarios, each tool result produced by running the **real tool function**:

| scenario | teaches |
|---|---|
| single call (calc, unit, weather, search, currency, bmi, tip, dates, timer, reminder, time) | pick the tool, fill arguments from the user's words |
| `parallel_weather` | two calls in one turn, compare two results |
| `weather_then_convert` | **sequential** calls: use result 1 as argument of call 2 |
| `tool_error` | read an error and explain it |
| `missing_tool` | the needed tool is *not offered* → say so, don't hallucinate a call |
| `no_tool_needed` | tools offered, plain knowledge question → answer directly |

Each conversation shows 1–6 tools (needed + random distractors, shuffled), random system prompts, random polite prefixes/suffixes
(so the model must *copy* values, see [15](15_answer_quality.md)), and is 50% `/think`, 50% `/no_think`. `tests/test_synthetic_data.py` verifies, over thousands of samples, that only offered tools are called, every
call is followed by exactly one result in order, and final answers copy the tool output.

## 8. Limits to expect
* The model is excellent at the **trained** tools and formats, and will *partly* generalise to a new tool with a similar schema —
  not reliably. For your own tool, add 200–500 synthetic examples (copy a scenario in `synthetic_tools.py`) and run SFT again.
* A 100M model sometimes picks the right tool but copies an argument imperfectly (e.g. a city name). `scripts.evaluate` reports
  valid-call %, right-tool %, exact-arguments % and "final answer uses the tool result" %.
