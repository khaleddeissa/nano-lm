"""Machine checks of an agent answer against a sample's `expect` spec."""
from __future__ import annotations

import re

from ..agent import AgentOutput
from ..tools.builtin import calculator
from ..tools.demo import web_search

ABSTAIN = ["don't know", "do not know", "not familiar", "can't", "cannot", "unable", "not sure", "doesn't say",
           "does not say", "doesn't mention", "no information", "don't have", "do not have", "no tool", "can't know"]


def has_loop(text: str, n: int = 4, times: int = 4) -> bool:
    """True if some n-word phrase repeats `times`+ times in a row (the classic tiny-model failure)."""
    w = text.lower().split()
    for p in range(1, 9):
        need = times if p >= 3 else times * 2
        for i in range(0, len(w) - p * need + 1):
            if all(w[i + k] == w[i + k % p] for k in range(p * need)):
                return True
    return False


def _num_equal(a: str, b: str) -> bool:
    """Same value (e.g. '12*5' == '60'); if an expression can't be evaluated (12/0) compare the text."""
    try:
        return abs(float(calculator(a)) - float(calculator(b))) < 1e-6
    except Exception:
        return re.sub(r"\s+", "", a) == re.sub(r"\s+", "", b)


def _call_matches(got, want: dict, search_answer: str | None) -> bool:
    if got.name != want["name"]:
        return False
    if want["name"] == "web_search" and search_answer:
        try:
            return search_answer.lower() in web_search(got.arguments.get("query", ""))[0]["snippet"].lower()
        except Exception:
            return False
    if want["name"] == "calculator":
        return _num_equal(str(got.arguments.get("expression", "")), want["arguments"]["expression"])
    return got.arguments == want["arguments"]


def check(expect: dict, out: AgentOutput) -> tuple[bool, str]:
    final = out.message.content or ""
    low = final.lower()
    all_calls = [c for m in out.new_messages for c in m.tool_calls]
    if not final.strip():
        return False, "empty final answer"
    if out.finish_reason in ("length", "repetition", "max_tool_rounds"):
        return False, f"did not finish cleanly ({out.finish_reason})"
    if has_loop(final):
        return False, "repeating loop"
    if expect.get("no_calls") and all_calls:
        return False, "called a tool when it should not"
    if "calls" in expect:
        first = [c for c in out.new_messages[0].tool_calls]
        want = expect["calls"]
        if len(first) != len(want) or not all(_call_matches(g, w, expect.get("search_answer")) for g, w in zip(first, want)):
            return False, f"wrong tool call: got {[(c.name, c.arguments) for c in first]}"
    for key in ("contains", "final_contains"):
        for s in expect.get(key, []):
            if s.lower() not in low:
                return False, f"answer lacks '{s}'"
    if expect.get("any_of") and not any(s.lower() in low for s in expect["any_of"]):
        return False, "answer lacks any expected phrase"
    if expect.get("abstain") and not any(p in low for p in ABSTAIN):
        return False, "should have declined / said it doesn't know"
    if expect.get("yes") and not re.match(r"\W*yes\b", low):
        return False, "should answer yes"
    if expect.get("no") and not re.match(r"\W*no\b", low):
        return False, "should answer no"
    return True, "ok"


_STOP = set("the a an is are was were of in on at to for and or what which who whom how why when where does do did can could "
            "you me my your tell please about this that these those with from there here it its be been being give name "
            "answer question short briefly quick thanks thank hello hey just cheers many".split())


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in _STOP and len(w) > 2}


def check_appropriate(expect: dict, question: str, out: AgentOutput) -> tuple[bool, str]:
    """Is the reply a sensible *kind* of answer to this question, even if its facts are wrong?

    "Accra is the capital of Argentina." -> appropriate (on-topic, right shape, wrong fact).
    "There are 30 seconds in a 3."       -> NOT appropriate (word salad / unrelated).
    """
    final = (out.message.content or "").strip()
    low = final.lower()
    all_calls = [c for m in out.new_messages for c in m.tool_calls]
    if out.finish_reason in ("length", "repetition"):
        return False, f"did not finish cleanly ({out.finish_reason})"
    if "calls" in expect:                      # tool questions: must be a valid call to the right tool, then a reply
        first = out.new_messages[0].tool_calls
        if not first or [c.name for c in first] != [c["name"] for c in expect["calls"]]:
            return False, "no valid call to the right tool"
        return (True, "ok") if final else (False, "empty final answer")
    if expect.get("no_calls") and all_calls:
        return False, "called a tool when it should not"
    if not final or len(final) > 400 or has_loop(final):
        return False, "empty, too long or repeating"
    if expect.get("yes") or expect.get("no"):
        return (True, "ok") if re.match(r"\W*(yes|no)\b", low) else (False, "not a yes/no answer")
    if expect.get("abstain") and any(p in low for p in ABSTAIN):
        return True, "ok"
    if any(s.lower() in low for s in expect.get("contains", []) + expect.get("final_contains", [])):
        return True, "ok"                      # it is right, hence appropriate
    if expect.get("any_of") and any(s.lower() in low for s in expect["any_of"]):
        return True, "ok"
    if _content_words(question) & _content_words(final):
        return True, "ok"                      # on topic: talks about what was asked
    return False, "off-topic / unrelated to the question"
