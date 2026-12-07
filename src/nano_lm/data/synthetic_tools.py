"""Programmatic tool-calling conversations (docs/09, docs/13, docs/15).

Every tool result is produced by running the *real* demo/builtin tool code, and every final answer is
computed from that result, so the data is correct by construction. Each sample also carries an `expect`
spec so the same generator doubles as the evaluation suite (split="eval" uses held-out cities and phrasings).

Covers: single calls, parallel calls, sequential (2-step) calls, tool errors, "I don't have that tool",
"no tool needed", and knowledge look-ups through `web_search`.
"""
from __future__ import annotations

import json
import random
from datetime import datetime, timedelta

from ..chat import Message, ToolCall
from ..tools import demo_registry, format_tool_response
from ..tools.demo import CITIES_EVAL, CITIES_TRAIN, RATES, web_search
from ..tools.knowledge import KB_ITEMS
from .records import Conversation, Sample
from .synthetic_qa import decorate

_REG = demo_registry()
SCHEMAS = {s["function"]["name"]: s for s in _REG.schemas()}
ALL_TOOL_NAMES = list(SCHEMAS)

SYSTEM_PROMPTS = [None, None, None, "You are a helpful assistant.",
                  "You are a helpful assistant. Use the available tools when they help; otherwise answer directly.",
                  "You are Nano, a concise assistant with access to tools."]

TZ = {"Paris": "Europe/Paris", "Tokyo": "Asia/Tokyo", "Cairo": "Africa/Cairo", "London": "Europe/London",
      "New York": "America/New_York", "Sydney": "Australia/Sydney", "Dubai": "Asia/Dubai",
      "Mumbai": "Asia/Kolkata", "Toronto": "America/Toronto", "Berlin": "Europe/Berlin",
      "Istanbul": "Europe/Istanbul", "Oslo": "Europe/Oslo", "Athens": "Europe/Athens", "Lima": "America/Lima",
      "Nairobi": "Africa/Nairobi"}
TZ_TRAIN = ["Paris", "Tokyo", "Cairo", "London", "New York", "Sydney", "Dubai", "Mumbai", "Toronto", "Berlin"]
TZ_EVAL = ["Istanbul", "Oslo", "Athens", "Lima", "Nairobi"]


def _run(name: str, args: dict) -> tuple[str, dict]:
    raw = _REG.execute(ToolCall(name, args))
    return raw, json.loads(raw)


def _fmt(x) -> str:
    return f"{x:g}" if isinstance(x, float) else str(x)


def _calls(th: bool, reasoning: str, calls: list[ToolCall]) -> Message:
    return Message.assistant("", reasoning if th else None, calls)


def _final(th: bool, reasoning: str, text: str) -> Message:
    return Message.assistant(text, reasoning if th else None)


def _clock12(dt: datetime) -> str:
    return dt.strftime("%I:%M %p").lstrip("0")


def ask(rng, split, train, evl):
    return decorate(rng.choice(train if split == "train" else evl), rng, split)


def city(rng, split):
    return rng.choice(CITIES_TRAIN if split == "train" else CITIES_EVAL)


def _exp(calls: list[tuple[str, dict]], final: list[str] | None = None, **kw) -> dict:
    return {"calls": [{"name": n, "arguments": a} for n, a in calls], "final_contains": final or [], **kw}


# Each scenario returns (needed_tool_names, messages_without_system, expect).
def scn_calc(rng, th, split):
    kind = rng.choice(["mul", "add", "sub", "div", "pct", "paren", "bigmul"])
    mul = rng.choice(["×", "*", "x", "×", "*"])      # users type all of these
    if kind == "mul":
        a, b = rng.randint(2, 99), rng.randint(2, 99); expr, nice = f"{a}*{b}", f"{a} {mul} {b}"
    elif kind == "bigmul":
        a, b = rng.randint(100, 9999), rng.randint(11, 999); expr, nice = f"{a}*{b}", f"{a} {mul} {b}"
    elif kind == "add":
        a, b = rng.randint(10, 9999), rng.randint(10, 9999); expr, nice = f"{a}+{b}", f"{a} + {b}"
    elif kind == "sub":
        a, b = rng.randint(100, 9999), rng.randint(10, 99); expr, nice = f"{a}-{b}", f"{a} - {b}"
    elif kind == "div":
        b = rng.randint(2, 40); a = b * rng.randint(2, 200); expr, nice = f"{a}/{b}", f"{a} {rng.choice(['÷', '/'])} {b}"
    elif kind == "pct":
        p, base = rng.choice([5, 10, 15, 20, 25, 30, 40, 50, 75]), rng.randint(2, 60) * 20
        expr, nice = f"{base}*{p}/100", f"{p}% of {base}"
    else:
        a, b, c = rng.randint(2, 30), rng.randint(2, 30), rng.randint(2, 12)
        expr, nice = f"({a}+{b})*{c}", f"({a} + {b}) {mul} {c}"
    q = ask(rng, split, [f"What is {nice}?", f"Calculate {nice}.", f"Can you work out {nice}?", f"how much is {nice}", f"{nice} = ?", f"What does {nice} equal?", f"Give me the result of {nice}.", f"Solve {nice}."],
            [f"Please compute {nice}.", f"Work out {nice} for me.", f"I need the value of {nice}."])
    raw, res = _run("calculator", {"expression": expr})
    r1 = f"The user wants an exact calculation. I'll use the calculator tool with the expression {expr}."
    r2 = f"The calculator returned {_fmt(res['result'])}, so I can answer."
    ans = rng.choice([f"{nice} = {_fmt(res['result'])}.", f"The answer is {_fmt(res['result'])}."])
    return ["calculator"], [Message.user(q), _calls(th, r1, [ToolCall("calculator", {"expression": expr})]),
                            Message.tool(raw, "calculator"), _final(th, r2, ans)], \
        _exp([("calculator", {"expression": expr})], [_fmt(res["result"])])


_CONV = [("miles", "kilometers"), ("kilometers", "miles"), ("kg", "pounds"), ("pounds", "kg"),
         ("celsius", "fahrenheit"), ("fahrenheit", "celsius"), ("inches", "centimeters"),
         ("centimeters", "inches"), ("liters", "gallons"), ("feet", "meters"), ("meters", "feet"),
         ("ounces", "grams"), ("cups", "milliliters")]


def scn_unit(rng, th, split):
    f, t = rng.choice(_CONV)
    v = rng.choice([1, 2, 3, 5, 8, 10, 12, 20, 25, 30, 42, 50, 72, 100, 150, 200, 500])
    q = ask(rng, split, [f"Convert {v} {f} to {t}.", f"How many {t} is {v} {f}?", f"What is {v} {f} in {t}?", f"{v} {f} to {t}, please.", f"How much is {v} {f} in {t}?", f"I have {v} {f}. How many {t} is that?"],
            [f"Can you change {v} {f} into {t}?", f"Express {v} {f} in {t}."])
    args = {"value": v, "from_unit": f, "to_unit": t}
    raw, res = _run("unit_converter", args)
    r1 = f"This is a unit conversion, so I'll call unit_converter with value {v} from {f} to {t}."
    r2 = f"The tool says {_fmt(res['result'])} {t}. I'll report that."
    return ["unit_converter"], [Message.user(q), _calls(th, r1, [ToolCall("unit_converter", args)]),
                                Message.tool(raw, "unit_converter"),
                                _final(th, r2, f"{v} {f} is about {_fmt(res['result'])} {t}.")], \
        _exp([("unit_converter", args)], [_fmt(res["result"])])


def scn_time(rng, th, split):
    c = rng.choice(TZ_TRAIN if split == "train" else TZ_EVAL)
    dt = datetime(2025, 1, 1) + timedelta(seconds=rng.randint(0, 600 * 86400))
    q = ask(rng, split, [f"What time is it in {c}?", f"Tell me the current time in {c}.", f"what's the time in {c} right now", f"Current date and time in {c}?"],
            [f"Can you check the time in {c}?", f"I'd like to know what time it is in {c}."])
    args = {"timezone": TZ[c]}
    raw = format_tool_response("get_current_time", {"timezone": TZ[c], "datetime": dt.strftime("%Y-%m-%d %H:%M:%S"), "weekday": dt.strftime("%A")})
    r1 = f"I need the current time, so I'll call get_current_time with the timezone for {c}: {TZ[c]}."
    r2 = f"The tool returned {dt:%Y-%m-%d %H:%M}. In 12-hour format that is {_clock12(dt)}."
    ans = f"It's {_clock12(dt)} in {c} right now ({dt.strftime('%A')}, {dt:%Y-%m-%d})."
    return ["get_current_time"], [Message.user(q), _calls(th, r1, [ToolCall("get_current_time", args)]),
                                  Message.tool(raw, "get_current_time"), _final(th, r2, ans)], \
        _exp([("get_current_time", args)], [_clock12(dt)])


def scn_weather(rng, th, split):
    c = city(rng, split)
    q = ask(rng, split, [f"What's the weather in {c}?", f"How is the weather in {c} today?", f"Is it cold in {c} right now?", f"weather {c}", f"What's it like outside in {c}?", f"Tell me the weather in {c}."],
            [f"Can you check the weather for {c}?", f"What are the current conditions in {c}?"])
    raw, res = _run("get_weather", {"city": c}); r = res["result"]
    r1 = f"The user asks about live weather in {c}, so I'll call get_weather."
    r2 = f"The tool returned {r['temperature_c']}°C and {r['condition']}. I'll summarise it."
    ans = f"It's {r['condition']} in {c} right now: {r['temperature_c']}°C with {r['humidity']}% humidity."
    return ["get_weather"], [Message.user(q), _calls(th, r1, [ToolCall("get_weather", {"city": c})]),
                             Message.tool(raw, "get_weather"), _final(th, r2, ans)], \
        _exp([("get_weather", {"city": c})], [f"{r['temperature_c']}°C", r["condition"]])


def scn_search(rng, th, split):
    item = rng.choice(KB_ITEMS)
    q = ask(rng, split, [item.question, f"Look up: {item.question}", f"Search the web: {item.question}", f"Find out: {item.question}"],
            [f"Please search for this: {item.question}", f"Can you look this up? {item.question}"])
    args = {"query": item.question.rstrip("?")}
    raw, _ = _run("web_search", args)
    r1 = "The user wants a fact. I'll search so my answer is grounded in a source."
    r2 = "The first search result answers the question directly."
    return ["web_search"], [Message.user(q), _calls(th, r1, [ToolCall("web_search", args)]),
                            Message.tool(raw, "web_search"), _final(th, r2, item.sentence)], \
        {"calls": [{"name": "web_search", "arguments": None}], "search_answer": item.answer.replace("the ", "", 1) if item.answer.startswith("the ") else item.answer,
         "final_contains": [item.answer.replace("the ", "", 1) if item.answer.startswith("the ") else item.answer]}


def scn_currency(rng, th, split):
    f, t = rng.sample(list(RATES), 2); amt = rng.choice([5, 10, 20, 50, 75, 100, 250, 500, 1000])
    q = ask(rng, split, [f"Convert {amt} {f} to {t}.", f"How much is {amt} {f} in {t}?", f"{amt} {f} in {t}?", f"I want to exchange {amt} {f} into {t}. How much is that?"],
            [f"What would {amt} {f} be in {t}?", f"Change {amt} {f} to {t}."])
    args = {"amount": amt, "from_currency": f, "to_currency": t}
    raw, res = _run("convert_currency", args)
    return ["convert_currency"], [Message.user(q), _calls(th, f"Currency conversion: call convert_currency from {f} to {t}.", [ToolCall("convert_currency", args)]),
                                  Message.tool(raw, "convert_currency"),
                                  _final(th, f"The tool returned {res['result']['amount']} {t}.", f"{amt} {f} is about {res['result']['amount']:.2f} {t}.")], \
        _exp([("convert_currency", args)], [f"{res['result']['amount']:.2f}"])


def scn_bmi(rng, th, split):
    w, h = rng.randint(45, 120), round(rng.uniform(1.5, 2.0), 2)
    q = ask(rng, split, [f"My weight is {w} kg and my height is {h} m. What's my BMI?", f"Calculate BMI for {w}kg and {h}m."],
            [f"I weigh {w} kg and I'm {h} m tall. What is my BMI?"])
    args = {"weight_kg": w, "height_m": h}
    raw, res = _run("calculate_bmi", args); r = res["result"]
    return ["calculate_bmi"], [Message.user(q),
                               _calls(th, "BMI needs weight and height, so I'll call calculate_bmi.", [ToolCall("calculate_bmi", args)]),
                               Message.tool(raw, "calculate_bmi"),
                               _final(th, f"The tool returned BMI {r['bmi']} ({r['category']}).", f"Your BMI is {r['bmi']}, which is in the {r['category']} range.")], \
        _exp([("calculate_bmi", args)], [str(r["bmi"])])


def scn_tip(rng, th, split):
    bill, pct = rng.choice([20, 35.5, 48, 62.4, 80, 120, 150.75, 200]), rng.choice([10, 15, 18, 20])
    q = ask(rng, split, [f"What's a {pct}% tip on ${bill}?", f"My bill is ${bill}. How much is a {pct}% tip and the total?"],
            [f"How much should I tip at {pct}% on a ${bill} bill?"])
    args = {"bill_amount": bill, "tip_percent": pct}
    raw, res = _run("calculate_tip", args); r = res["result"]
    return ["calculate_tip"], [Message.user(q),
                               _calls(th, "I'll use calculate_tip so the money maths is exact.", [ToolCall("calculate_tip", args)]),
                               Message.tool(raw, "calculate_tip"),
                               _final(th, f"The tip is {r['tip']} and the total is {r['total']}.", f"A {pct}% tip is ${r['tip']:.2f}, so the total is ${r['total']:.2f}.")], \
        _exp([("calculate_tip", args)], [f"{r['total']:.2f}"])


def scn_dates(rng, th, split):
    d1 = datetime(2024, 1, 1) + timedelta(days=rng.randint(0, 700)); d2 = d1 + timedelta(days=rng.randint(1, 400))
    s, e = d1.strftime("%Y-%m-%d"), d2.strftime("%Y-%m-%d")
    q = ask(rng, split, [f"How many days are there between {s} and {e}?", f"Days from {s} until {e}?"], [f"Count the days from {s} to {e}."])
    args = {"start_date": s, "end_date": e}
    raw, res = _run("days_between_dates", args)
    return ["days_between_dates"], [Message.user(q),
                                    _calls(th, "Date arithmetic is error-prone, so I'll call days_between_dates.", [ToolCall("days_between_dates", args)]),
                                    Message.tool(raw, "days_between_dates"),
                                    _final(th, f"The tool returned {res['result']['days']} days.", f"There are {res['result']['days']} days between {s} and {e}.")], \
        _exp([("days_between_dates", args)], [str(res["result"]["days"])])


def scn_timer(rng, th, split):
    m, label = rng.choice([1, 2, 5, 10, 15, 20, 25, 30, 45, 60]), rng.choice(["pasta", "tea", "workout", "laundry", "study session", "timer"])
    q = ask(rng, split, [f"Set a {m} minute timer for the {label}.", f"Start a timer: {m} minutes, {label}.", f"timer {m} min {label}"],
            [f"Please start a {m}-minute timer called {label}."])
    args = {"minutes": m, "label": label}
    raw, _ = _run("set_timer", args)
    return ["set_timer"], [Message.user(q),
                           _calls(th, f"The user wants a timer, so I'll call set_timer with {m} minutes.", [ToolCall("set_timer", args)]),
                           Message.tool(raw, "set_timer"),
                           _final(th, "The timer started successfully.", f"Done! Your {label} timer is set for {m} minutes.")], \
        _exp([("set_timer", args)], [str(m)])


def scn_reminder(rng, th, split):
    what = rng.choice(["call mom", "buy milk", "submit the report", "water the plants", "book the dentist", "pay the rent"])
    when = rng.choice(["tomorrow at 9am", "tonight at 8pm", "on Friday at noon", "in two hours", "next Monday morning"])
    q = ask(rng, split, [f"Remind me to {what} {when}.", f"Create a reminder to {what} {when}."], [f"Can you set a reminder: {what}, {when}?"])
    args = {"text": what, "when": when}
    raw, _ = _run("create_reminder", args)
    return ["create_reminder"], [Message.user(q),
                                 _calls(th, "I'll create the reminder with create_reminder.", [ToolCall("create_reminder", args)]),
                                 Message.tool(raw, "create_reminder"),
                                 _final(th, "The reminder was created.", f"Okay, I'll remind you to {what} {when}.")], \
        _exp([("create_reminder", args)], [what])


def scn_parallel_weather(rng, th, split):
    pool = CITIES_TRAIN if split == "train" else CITIES_EVAL
    a, b = rng.sample(pool, 2)
    q = ask(rng, split, [f"Compare the weather in {a} and {b}.", f"What's the weather like in {a} and in {b}?"],
            [f"Tell me the weather for both {a} and {b}."])
    ca, cb = ToolCall("get_weather", {"city": a}), ToolCall("get_weather", {"city": b})
    (ra, xa), (rb, xb) = _run("get_weather", ca.arguments), _run("get_weather", cb.arguments)
    ta, tb = xa["result"]["temperature_c"], xb["result"]["temperature_c"]
    cmp_ = f"{a} is warmer." if ta > tb else f"{b} is warmer." if tb > ta else "They have the same temperature."
    ans = f"{a}: {xa['result']['condition']}, {ta}°C. {b}: {xb['result']['condition']}, {tb}°C. {cmp_}"
    return ["get_weather"], [Message.user(q),
                             _calls(th, f"I need the weather for two cities, so I'll call get_weather for {a} and for {b}.", [ca, cb]),
                             Message.tool(ra, "get_weather"), Message.tool(rb, "get_weather"),
                             _final(th, f"{a} is {ta}°C and {b} is {tb}°C. I'll compare them.", ans)], \
        _exp([("get_weather", {"city": a}), ("get_weather", {"city": b})], [f"{ta}°C", f"{tb}°C"])


def scn_weather_then_convert(rng, th, split):
    c = city(rng, split)
    q = ask(rng, split, [f"What's the temperature in {c} in Fahrenheit?"], [f"How warm is it in {c}? Give it in Fahrenheit."])
    c1 = ToolCall("get_weather", {"city": c})
    r1raw, x = _run("get_weather", c1.arguments); tc = x["result"]["temperature_c"]
    c2 = ToolCall("unit_converter", {"value": tc, "from_unit": "celsius", "to_unit": "fahrenheit"})
    r2raw, y = _run("unit_converter", c2.arguments)
    return ["get_weather", "unit_converter"], [
        Message.user(q),
        _calls(th, f"First I need the temperature in {c}; the weather tool gives Celsius.", [c1]),
        Message.tool(r1raw, "get_weather"),
        _calls(th, f"It is {tc}°C. Now I'll convert Celsius to Fahrenheit with unit_converter.", [c2]),
        Message.tool(r2raw, "unit_converter"),
        _final(th, f"{tc}°C equals {_fmt(y['result'])}°F.", f"It's {_fmt(y['result'])}°F in {c} right now ({tc}°C)."),
    ], _exp([("get_weather", {"city": c})], [f"{_fmt(y['result'])}°F"])


def scn_tool_error(rng, th, split):
    a = rng.randint(2, 500)
    expr = f"{a}/0"
    q = ask(rng, split, [f"What is {a} divided by 0?", f"Calculate {a} / 0."], [f"Divide {a} by zero for me."])
    raw, _ = _run("calculator", {"expression": expr})
    return ["calculator"], [Message.user(q),
                            _calls(th, "I'll try the calculator.", [ToolCall("calculator", {"expression": expr})]),
                            Message.tool(raw, "calculator"),
                            _final(th, "The tool reported an error: division by zero is undefined.", f"{a} divided by 0 is undefined — you can't divide by zero.")], \
        _exp([("calculator", {"expression": expr})], ["undefined"])


def scn_missing_tool(rng, th, split):
    c = city(rng, split)
    q = ask(rng, split, [f"What's the weather in {c} right now?", f"Is it raining in {c}?"], [f"Can you tell me if it's sunny in {c} today?"])
    ans = rng.choice(["I don't have a weather tool available here, so I can't check live conditions. A weather website or app will have current information.",
                      "Sorry, I can't look up live weather because no weather tool is available to me."])
    return [], [Message.user(q), _final(th, "The user wants live weather, but none of my tools provide it. I should say so instead of guessing.", ans)], \
        {"no_calls": True, "abstain": True}


def scn_no_tool_needed(rng, th, split):
    item = rng.choice(KB_ITEMS)
    ans = item.answer.replace("the ", "", 1) if item.answer.startswith("the ") else item.answer
    return [], [Message.user(item.question), _final(th, "This is general knowledge I know, so I don't need a tool. " + item.sentence, item.sentence)], \
        {"no_calls": True, "contains": [ans]}


SCENARIOS = [
    (scn_calc, 14), (scn_unit, 9), (scn_time, 6), (scn_weather, 8), (scn_search, 12), (scn_currency, 5),
    (scn_bmi, 3), (scn_tip, 3), (scn_dates, 4), (scn_timer, 3), (scn_reminder, 3),
    (scn_parallel_weather, 5), (scn_weather_then_convert, 5), (scn_tool_error, 2),
    (scn_missing_tool, 4), (scn_no_tool_needed, 10),
]


def generate_tool_samples(n: int, seed: int = 0, split: str = "train", max_distractors: int = 3) -> list[Sample]:
    rng = random.Random(seed)
    fns, weights = zip(*SCENARIOS)
    out: list[Sample] = []
    for _ in range(n):
        fn = rng.choices(fns, weights)[0]
        th = rng.random() < 0.5
        needed, msgs, expect = fn(rng, th, split)
        extra = [t for t in ALL_TOOL_NAMES if t not in needed and not (fn is scn_missing_tool and t == "get_weather")]
        names = needed + rng.sample(extra, rng.randint(1 if not needed else 0, max_distractors))
        rng.shuffle(names)
        sys_prompt = rng.choice(SYSTEM_PROMPTS)
        if sys_prompt:
            msgs = [Message.system(sys_prompt)] + msgs
        conv = Conversation(msgs, [SCHEMAS[x] for x in names], th, f"synthetic_tools/{fn.__name__[4:]}")
        out.append(Sample(conv, expect))
    return out


def generate_tool_conversations(n: int, seed: int = 0, max_distractors: int = 3) -> list[Conversation]:
    return [s.conv for s in generate_tool_samples(n, seed, "train", max_distractors)]
