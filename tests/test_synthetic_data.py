import json
import re
from collections import Counter

from nano_lm.chat import encode_for_training
from nano_lm.data.identity import generate_identity_conversations
from nano_lm.data.synthetic_reasoning import generate_reasoning_conversations
from nano_lm.data.synthetic_tools import generate_tool_conversations
from nano_lm.tools.demo import web_search
from nano_lm.tools.knowledge import KB_ITEMS


def test_every_fact_is_retrievable_by_its_own_query():
    miss = [i.question for i in KB_ITEMS
            if i.answer.replace("the ", "", 1).lower() not in web_search(i.question.rstrip("?"))[0]["snippet"].lower()]
    assert not miss, miss


def test_tool_conversations_are_well_formed():
    convs = generate_tool_conversations(3000, seed=1)
    kinds = Counter(c.source for c in convs)
    assert len(kinds) == 16, kinds
    for c in convs:
        names = {t["function"]["name"] for t in c.tools}
        for i, m in enumerate(c.messages):
            if m.role == "assistant" and m.tool_calls:
                assert all(tc.name in names for tc in m.tool_calls)          # only calls offered tools
                nxt = c.messages[i + 1:i + 1 + len(m.tool_calls)]
                assert [x.role for x in nxt] == ["tool"] * len(m.tool_calls)   # one result per call, in order
                assert [x.name for x in nxt] == [tc.name for tc in m.tool_calls]
            if m.role == "tool":
                payload = json.loads(m.content)
                if "error" in payload:
                    assert c.source.endswith("tool_error")
        assert c.messages[-1].role == "assistant" and c.messages[-1].content
        if c.source.endswith("missing_tool"):
            assert "get_weather" not in names
        if not c.thinking:
            assert all(m.reasoning is None for m in c.messages)
        else:
            assert all(m.reasoning for m in c.messages if m.role == "assistant")


def test_tool_answers_copy_the_tool_result():
    for c in generate_tool_conversations(500, seed=2):
        if c.source.endswith("calc"):
            res = json.loads(c.messages[-2].content)["result"]
            assert str(res) in c.messages[-1].content


def test_reasoning_answers_are_correct():
    convs = generate_reasoning_conversations(4000, seed=3)
    for c in convs:
        q, a = c.messages[0].content, c.messages[-1].content
        if c.source.endswith("story_math") and "gives away" in q:
            x, y, z = map(int, re.findall(r"\d+", q)[:3])
            assert str(x + y - z) in a
        if c.source.endswith("sort"):
            nums = list(map(int, re.findall(r"\d+", q.split(":")[1])))
            want = sorted(nums, reverse="largest to smallest" in q)
            assert a.endswith("Sorted: " + ", ".join(map(str, want)) + ".")
        if c.source.endswith("letter_count"):
            letter, word = re.findall(r"'([a-z]+)'", q)[0], re.findall(r"'([a-z]+)'|word (\w+)", q)[-1]
            word = word[0] or word[1]
            n = word.count(letter)
            assert f"appears {n} time" in a
        if c.source.endswith("decimals") and q.startswith("Which"):
            a1, b1 = map(float, re.findall(r"\d+\.?\d*", q))
            assert str(max(a1, b1)) in a
        if c.source.endswith("weekday"):
            days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            d = next(x for x in days if x in q); n = int(re.findall(r"(\d+) days", q)[0])
            want = days[(days.index(d) - n) % 7] if "ago" in q else days[(days.index(d) + n) % 7]
            assert want in a
    think = [c for c in convs if c.thinking]
    assert 0.6 < len(think) / len(convs) < 0.9


def test_everything_tokenizes_with_loss_on_assistant_only(tok):
    convs = (generate_tool_conversations(200, 4) + generate_reasoning_conversations(200, 4)
             + generate_identity_conversations(50, 4))
    for c in convs:
        ids, mask = encode_for_training(c.messages, tok, c.tools, c.thinking)
        assert sum(mask) > 0 and len(ids) == len(mask)
        assert tok.im_end_id in [i for i, m in zip(ids, mask) if m]       # model learns to stop
        first_trained = mask.index(1)
        assert all(m == 0 for m in mask[:first_trained])
