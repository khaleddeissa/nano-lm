"""The answer-quality data must be *self-consistent*: gold answers pass their own checks."""
import re

from nano_lm.agent import AgentOutput, Usage
from nano_lm.data import generate_reasoning_samples, generate_skill_samples, generate_tool_samples
from nano_lm.data.synthetic_qa import (NAMES_EVAL, NAMES_TRAIN, PLACES_EVAL, PLACES_TRAIN, Q_FORMS, WRAP_EVAL,
                                       WRAP_TRAIN, fix_articles)
from nano_lm.evaluation import build_quality_suite, check, has_loop
from nano_lm.evaluation.suites import _case
from nano_lm.tools.demo import CITIES_EVAL, CITIES_TRAIN
from nano_lm.tools.knowledge import KB_ITEMS


def gold_output(sample) -> AgentOutput:
    msgs = sample.conv.messages
    last_user = max(i for i, m in enumerate(msgs) if m.role == "user")
    produced = msgs[last_user + 1:]
    return AgentOutput(message=[m for m in produced if m.role == "assistant"][-1], new_messages=produced,
                       usage=Usage(), finish_reason="stop")


def test_gold_answers_pass_their_own_expectations():
    samples = []
    for split in ("train", "eval"):
        samples += generate_skill_samples(3000, 5, split) + generate_tool_samples(3000, 6, split) \
            + generate_reasoning_samples(2000, 7, split)
    bad = []
    for s in samples:
        ok, why = check(s.expect, gold_output(s))
        if not ok:
            bad.append((s.conv.source, why, s.conv.messages[-1].content[:80]))
    assert not bad, bad[:8]


def test_eval_uses_held_out_phrasings_and_names():
    for topic, (tr, ev) in Q_FORMS.items():
        assert not set(tr) & set(ev), topic
    assert not set(WRAP_TRAIN) & set(WRAP_EVAL)
    assert not set(NAMES_TRAIN) & set(NAMES_EVAL) and not set(PLACES_TRAIN) & set(PLACES_EVAL)
    assert not set(CITIES_TRAIN) & set(CITIES_EVAL)


def test_eval_prompts_never_leak_into_train():
    train = {s.conv.messages[-2].content if s.conv.messages[-1].role == "assistant" else "" for s in generate_skill_samples(20000, 1, "train")}
    ev = [c for c in build_quality_suite(400, 0, 0) if c.category in ("knowledge_qa", "grounded_qa")]
    overlap = sum(c.messages[-1].content in train for c in ev)
    assert overlap / len(ev) < 0.05      # held-out phrasing => (almost) no exact prompt overlap


def test_kb_is_consistent():
    assert len({i.question for i in KB_ITEMS}) == len(KB_ITEMS)
    assert all(i.answer and i.sentence.endswith((".", "!")) for i in KB_ITEMS)
    assert len(KB_ITEMS) > 400


def test_article_fixer_and_loop_detector():
    assert fix_articles("A owl hoots. Is a eagle a bird? a dog") == "An owl hoots. Is an eagle a bird? a dog"
    assert has_loop("the capital of the capital of the capital of the capital of the capital of")
    assert not has_loop("Paris is the capital of France and Rome is the capital of Italy.")


def test_suite_has_all_categories():
    cats = {c.category for c in build_quality_suite()}
    assert cats >= {"multi_turn_switch", "knowledge_qa", "grounded_qa", "honesty_idk", "multi_turn_memory", "exact_tasks", "tool_use",
                    "tool_multi_step", "tool_judgement", "reasoning_steps", "yes_no_and_logic", "chat_and_safety"}


def test_appropriateness_separates_wrong_from_gibberish():
    from nano_lm.chat import Message
    from nano_lm.evaluation import check_appropriate
    def out(text):
        m = Message.assistant(text)
        return AgentOutput(message=m, new_messages=[m], usage=Usage(), finish_reason="stop")
    q, exp = "What is the capital of Argentina?", {"contains": ["Buenos Aires"]}
    assert check(exp, out("Accra is the capital of Argentina."))[0] is False          # wrong ...
    assert check_appropriate(exp, q, out("Accra is the capital of Argentina."))[0]     # ... but appropriate
    assert not check_appropriate({"contains": ["Urdu"]}, "What do they speak in Pakistan?", out("There are 30 seconds in a 3."))[0]
    assert not check_appropriate(exp, q, out(""))[0]
    assert check_appropriate({"abstain": True}, "Capital of Zorbania?", out("I don't know of a country named Zorbania."))[0]
    assert not check_appropriate({"yes": True}, "Is Paris in France?", out("Banana river."))[0]


def test_prompt_decorations_are_disjoint_between_train_and_eval():
    from nano_lm.data.synthetic_qa import PRE_EVAL, PRE_TRAIN, SUF_EVAL, SUF_TRAIN
    assert not (set(PRE_TRAIN) & set(PRE_EVAL)) - {""}
    assert not (set(SUF_TRAIN) & set(SUF_EVAL)) - {""}
