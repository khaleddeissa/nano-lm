"""Programmatic reasoning problems with *computed* step-by-step solutions (docs/08, docs/13, docs/15).

Each generator returns (question, steps, answer, key). In /think mode the steps become the hidden
reasoning; in /no_think mode they are shown briefly in the answer. `key` is the string a correct final
answer must contain (used by the evaluation suite).
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta

from ..chat import Message
from ..tools.knowledge import KB_ITEMS
from .records import Conversation, Sample
from .synthetic_qa import NAMES_EVAL, NAMES_TRAIN, WORDS

NAMES = NAMES_TRAIN
ITEMS = ["apples", "marbles", "stickers", "books", "pencils", "cookies", "coins", "cards"]
RWORDS = WORDS + ["strawberry", "banana", "mississippi", "parallel", "committee", "necessary", "assistant", "elephant", "umbrella", "language"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
_POS = ["ones", "tens", "hundreds", "thousands"]


def _names(split):
    return NAMES_TRAIN if split == "train" else NAMES_EVAL


def gen_story_math(rng, split):
    n, item = rng.choice(_names(split)), rng.choice(ITEMS)
    kind = rng.choice(["gain_lose", "boxes", "shop"])
    if kind == "gain_lose":
        a, b = rng.randint(10, 60), rng.randint(2, 30); c = rng.randint(1, a + b - 1)
        q = f"{n} has {a} {item}, gets {b} more, and then gives away {c}. How many {item} does {n} have now?"
        steps = [f"Start with {a} {item}.", f"Getting {b} more: {a} + {b} = {a + b}.", f"Giving away {c}: {a + b} - {c} = {a + b - c}."]
        return q, steps, f"{n} has {a + b - c} {item} now.", str(a + b - c)
    if kind == "boxes":
        k, per, extra = rng.randint(2, 9), rng.randint(2, 12), rng.randint(1, 20)
        q = f"{n} fills {k} boxes with {per} {item} each, then finds {extra} more {item}. How many {item} is that in total?"
        steps = [f"{k} boxes × {per} {item} = {k * per}.", f"Adding the extra {extra}: {k * per} + {extra} = {k * per + extra}."]
        return q, steps, f"{n} has {k * per + extra} {item} in total.", str(k * per + extra)
    p1, p2, k1, k2 = rng.randint(2, 9), rng.randint(1, 8), rng.randint(2, 6), rng.randint(2, 6)
    q = f"A notebook costs ${p1} and a pen costs ${p2}. {n} buys {k1} notebooks and {k2} pens. How much does {n} pay?"
    steps = [f"Notebooks: {k1} × {p1} = {k1 * p1}.", f"Pens: {k2} × {p2} = {k2 * p2}.", f"Total: {k1 * p1} + {k2 * p2} = {k1 * p1 + k2 * p2}."]
    return q, steps, f"{n} pays ${k1 * p1 + k2 * p2}.", str(k1 * p1 + k2 * p2)


def _col_add(a: int, b: int) -> tuple[list[str], int]:
    sa, sb, carry, steps, digits = str(a)[::-1], str(b)[::-1], 0, [], []
    for i in range(max(len(sa), len(sb))):
        da = int(sa[i]) if i < len(sa) else 0
        db = int(sb[i]) if i < len(sb) else 0
        t = da + db + carry
        expr = f"{da} + {db}" + (f" + {carry}" if carry else "")
        steps.append(f"{_POS[i].capitalize()}: {expr} = {t}" + (f", write {t % 10} and carry 1." if t >= 10 else f", write {t}."))
        digits.append(t % 10)
        carry = t // 10
    if carry:
        steps.append("The final carry 1 goes in front.")
        digits.append(carry)
    res = int("".join(map(str, digits[::-1])))
    assert res == a + b
    return steps, res


def _col_sub(a: int, b: int) -> tuple[list[str], int]:  # a >= b
    sa, sb, borrow, steps, digits = str(a)[::-1], str(b)[::-1], 0, [], []
    for i in range(len(sa)):
        da = int(sa[i])
        db = int(sb[i]) if i < len(sb) else 0
        x, text = da - borrow, f"{da}"
        if borrow:
            text += f" - 1 = {x}"
        nb = 0
        if x < db:
            x += 10; nb = 1
            text += f", borrow 10 to make {x}"
        d = x - db
        steps.append(f"{_POS[i].capitalize()}: {text}; {x} - {db} = {d}.")
        digits.append(d)
        borrow = nb
    res = int("".join(map(str, digits[::-1])))
    assert res == a - b
    return steps, res


def gen_arith_steps(rng, split):
    kind = rng.choice(["add", "add", "sub", "sub", "mul1", "mul2"])
    if kind == "add":
        a, b = rng.randint(10, 9999), rng.randint(10, 9999)
        steps, res = _col_add(a, b)
        return f"What is {a} + {b}?", [f"Add column by column from the right."] + steps + [f"So {a} + {b} = {res}."], f"{a} + {b} = {res}.", str(res)
    if kind == "sub":
        a = rng.randint(100, 9999); b = rng.randint(10, a)
        steps, res = _col_sub(a, b)
        return f"What is {a} - {b}?", ["Subtract column by column from the right."] + steps + [f"So {a} - {b} = {res}."], f"{a} - {b} = {res}.", str(res)
    if kind == "mul1":
        a, b = rng.randint(11, 99), rng.randint(2, 9)
        t, o = a // 10 * 10, a % 10
        return (f"What is {a} × {b}?", [f"Split {a} into {t} + {o}.", f"{t} × {b} = {t * b}.", f"{o} × {b} = {o * b}.", f"{t * b} + {o * b} = {a * b}."],
                f"{a} × {b} = {a * b}.", str(a * b))
    a, b = rng.randint(11, 60), rng.randint(11, 40)
    t, o = b // 10 * 10, b % 10
    return (f"What is {a} × {b}?", [f"Split {b} into {t} + {o}.", f"{a} × {t} = {a * t}.", f"{a} × {o} = {a * o}.", f"{a * t} + {a * o} = {a * b}."],
            f"{a} × {b} = {a * b}.", str(a * b))


_ATTR = {"taller": ("tallest", "shortest"), "older": ("oldest", "youngest"),
         "faster": ("fastest", "slowest"), "heavier": ("heaviest", "lightest")}


def gen_ordering(rng, split):
    cmp_, (sup_hi, sup_lo) = rng.choice(list(_ATTR.items()))
    people = rng.sample(_names(split), rng.choice([3, 3, 4]))
    facts = [(people[i], people[i + 1]) for i in range(len(people) - 1)]
    rng.shuffle(facts)
    stmts = " ".join(f"{a} is {cmp_} than {b}." for a, b in facts)
    want_hi = rng.random() < 0.5
    sup = sup_hi if want_hi else sup_lo
    who = people[0] if want_hi else people[-1]
    q = f"{stmts} Who is the {sup}?"
    steps = [f"Write each statement as 'A > B' ({cmp_}): " + ", ".join(f"{a} > {b}" for a, b in facts) + ".",
             f"Chaining them gives {' > '.join(people)}.",
             f"The {sup} is at the {'start' if want_hi else 'end'} of the chain: {who}."]
    return q, steps, f"{who} is the {sup}.", who


def gen_weekday(rng, split):
    d, n = rng.randrange(7), rng.randint(2, 100)
    back = rng.random() < 0.3
    r = n % 7
    ans = DAYS[(d - r) % 7] if back else DAYS[(d + r) % 7]
    q = f"If today is {DAYS[d]}, what day was it {n} days ago?" if back else f"If today is {DAYS[d]}, what day will it be in {n} days?"
    steps = [f"{n} days = {n // 7} weeks and {r} days.", f"Whole weeks don't change the weekday, so only {r} days matter.",
             f"{DAYS[d]} {'minus' if back else 'plus'} {r} days is {ans}."]
    return q, steps, f"It {'was' if back else 'will be'} {ans}.", ans


def gen_sort(rng, split):
    nums = rng.sample(range(1, 100), rng.randint(4, 7))
    desc = rng.random() < 0.4
    s = sorted(nums, reverse=desc)
    q = f"Sort these numbers from {'largest to smallest' if desc else 'smallest to largest'}: {', '.join(map(str, nums))}."
    steps = [f"Numbers: {', '.join(map(str, nums))}.", f"The {'largest' if desc else 'smallest'} is {s[0]}.",
             f"Repeating for the rest gives: {', '.join(map(str, s))}."]
    return q, steps, f"Sorted: {', '.join(map(str, s))}.", ", ".join(map(str, s))


def gen_letter_count(rng, split):
    w = rng.choice(RWORDS)
    letter = rng.choice(sorted(set(w)))
    hits = [i + 1 for i, ch in enumerate(w) if ch == letter]
    q = rng.choice([f"How many times does the letter '{letter}' appear in '{w}'?", f"Count the '{letter}' letters in the word {w}."])
    steps = [f"Spell it out: {'-'.join(w)}.", f"Letters equal to '{letter}' are at positions: {', '.join(map(str, hits))}.", f"That is {len(hits)} in total."]
    return q, steps, f"The letter '{letter}' appears {len(hits)} time{'s' if len(hits) != 1 else ''} in '{w}'.", f"{len(hits)} time"


def gen_time_math(rng, split):
    start = datetime(2025, 1, 1, rng.randint(0, 23), rng.choice([0, 15, 30, 45]))
    h, m = rng.randint(0, 5), rng.choice([0, 15, 30, 45])
    if h == 0 and m == 0:
        h = 1
    end = start + timedelta(hours=h, minutes=m)
    f = lambda d: d.strftime("%I:%M %p").lstrip("0")  # noqa: E731
    q = f"A movie starts at {f(start)} and lasts {h} hours and {m} minutes. When does it end?"
    steps = [f"Add the hours: {f(start)} + {h} h = {f(start + timedelta(hours=h))}.", f"Add the minutes: + {m} min = {f(end)}."]
    return q, steps, f"The movie ends at {f(end)}.", f(end)


_CATS = [("cats", "mammals", "animals"), ("roses", "flowers", "plants"), ("squares", "rectangles", "shapes"),
         ("bloops", "razzies", "lazzies"), ("sparrows", "birds", "animals"), ("oaks", "trees", "plants")]


def gen_syllogism(rng, split):
    a, b, c = rng.choice(_CATS)
    kind = rng.choice(["all", "none", "some"])
    if kind == "all":
        return (f"All {a} are {b}. All {b} are {c}. Is every one of the {a} also one of the {c}?",
                [f"Every {a[:-1]} is in {b}.", f"Every member of {b} is in {c}.", f"So every {a[:-1]} is in {c}."], "Yes, every one of them is.", "Yes")
    if kind == "none":
        return (f"No {a} are {b}. Rex is one of the {a}. Is Rex one of the {b}?",
                [f"No {a} are {b}.", f"Rex is one of the {a}.", f"So Rex cannot be one of the {b}."], f"No, Rex is not one of the {b}.", "No")
    return (f"Some {a} are {b}. Rex is one of the {a}. Is Rex definitely one of the {b}?",
            [f"Only some {a} are {b}, not all.", f"Knowing Rex is one of the {a} does not tell us which group he is in."],
            "Not necessarily — we can't be sure from that information.", "Not necessarily")


def gen_discount(rng, split):
    price, pct = rng.randint(2, 30) * 10, rng.choice([10, 20, 25, 30, 50])
    disc = price * pct // 100
    q = f"A jacket costs ${price} and is on sale for {pct}% off. What is the sale price?"
    steps = [f"The discount is {pct}% of {price} = {price} × {pct} / 100 = {disc}.", f"Sale price = {price} - {disc} = {price - disc}."]
    return q, steps, f"The sale price is ${price - disc}.", str(price - disc)


def gen_decimals(rng, split):
    a = round(rng.uniform(0, 10), rng.choice([1, 2])); b = round(rng.uniform(0, 10), rng.choice([1, 2]))
    if a == b:
        b += 0.1
    a, b = round(a, 2), round(b, 2)
    big = a if a > b else b
    q = rng.choice([f"Which is larger, {a} or {b}?", f"Is {a} greater than {b}?"])
    steps = [f"Write both with two decimals: {a:.2f} and {b:.2f}.", f"Compare digit by digit: {big:.2f} is larger."]
    if q.startswith("Is"):
        return q, steps, f"{'Yes' if a > b else 'No'}, {a} is {'greater' if a > b else 'less'} than {b}.", "Yes" if a > b else "No"
    return q, steps, f"{big} is larger.", str(big)


def gen_fact(rng, split):
    it = rng.choice(KB_ITEMS)
    key = it.answer.replace("the ", "", 1) if it.answer.startswith("the ") else it.answer
    return it.question, [f"The question asks: {it.question}", f"From what I know: {it.sentence}"], it.sentence, key


GENERATORS = [(gen_story_math, 4), (gen_arith_steps, 8), (gen_ordering, 3), (gen_weekday, 3), (gen_sort, 2),
              (gen_letter_count, 3), (gen_time_math, 2), (gen_syllogism, 2), (gen_discount, 2), (gen_decimals, 2), (gen_fact, 3)]


def generate_reasoning_samples(n: int, seed: int = 0, split: str = "train", think_ratio: float = 0.75) -> list[Sample]:
    rng = random.Random(seed)
    fns, weights = zip(*GENERATORS)
    out = []
    for _ in range(n):
        fn = rng.choices(fns, weights)[0]
        q, steps, ans, key = fn(rng, split)
        src = f"synthetic_reasoning/{fn.__name__[4:]}"
        if rng.random() < think_ratio:
            conv = Conversation([Message.user(q), Message.assistant(ans, reasoning="\n".join(steps))], None, True, src)
        else:
            body = " ".join(steps) + "\n\n" + ans if fn is not gen_fact else ans
            conv = Conversation([Message.user(q), Message.assistant(body)], None, False, src)
        out.append(Sample(conv, {"contains": [key]}))
    return out


def generate_reasoning_conversations(n: int, seed: int = 0, think_ratio: float = 0.75) -> list[Conversation]:
    return [s.conv for s in generate_reasoning_samples(n, seed, "train", think_ratio)]
