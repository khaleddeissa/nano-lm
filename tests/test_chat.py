from nano_lm.chat import (Message, ToolCall, encode_chat, encode_for_training,
                          parse_assistant_text, render_text)
from nano_lm.chat.template import assistant_body
from nano_lm.tools import demo_registry

TOOLS = demo_registry().schemas()[:2]


def convo():
    return [
        Message.system("Be brief."),
        Message.user("What is 2+2?"),
        Message.assistant(reasoning="Use the calculator.", tool_calls=[ToolCall("calculator", {"expression": "2+2"})]),
        Message.tool('{"name": "calculator", "result": 4}', name="calculator"),
        Message.assistant("2+2 = 4.", reasoning="The tool returned 4."),
    ]


def test_role_aliases():
    assert Message("ai", "x").role == "assistant"
    assert Message("human", "x").role == "user"


def test_render_contains_system_tools_and_flags():
    t = render_text(convo(), TOOLS, thinking=True)
    assert t.startswith("<|im_start|>system\nBe brief.")
    assert "<tools>" in t and "/think" in t
    assert "<|im_start|>tool\n" in t
    assert render_text(convo(), None, thinking=False).count("<think>\n\n</think>") == 2


def test_generation_prompt_modes():
    m = [Message.user("hi")]
    assert render_text(m, thinking=True, add_generation_prompt=True).endswith("<|im_start|>assistant\n")
    assert render_text(m, thinking=False, add_generation_prompt=True).endswith("<think>\n\n</think>\n\n")


def test_parse_inverse_of_render():
    msg = convo()[2]
    body = assistant_body(msg, thinking=True)
    p = parse_assistant_text(body + "<|im_end|>")
    assert p.reasoning == "Use the calculator."
    assert p.tool_calls[0].name == "calculator" and p.tool_calls[0].arguments == {"expression": "2+2"}
    assert p.content == ""
    final = parse_assistant_text(assistant_body(convo()[4], True))
    assert final.content == "2+2 = 4." and final.reasoning == "The tool returned 4."


def test_parse_reports_bad_json():
    p = parse_assistant_text("<tool_call>\n{not json}\n</tool_call>")
    assert not p.tool_calls and p.errors


def test_loss_mask_only_covers_assistant_output(tok):
    ids, mask = encode_for_training(convo(), tok, None, True)
    assert len(ids) == len(mask) and 0 < sum(mask) < len(mask)
    trained = tok.decode([i for i, m in zip(ids, mask) if m])
    assert "Use the calculator." in trained and "<tool_call>" in trained and "2+2 = 4." in trained
    assert "Be brief." not in trained and "What is 2+2?" not in trained
    assert '"result": 4' not in trained  # tool output is context, never a target
    assert trained.count("<|im_end|>") == 2


def test_prompt_encoding_is_prefix_of_training_encoding(tok):
    full, _ = encode_for_training(convo(), tok, TOOLS, True)
    prompt = encode_chat(convo()[:3], tok, TOOLS, True)
    # the prompt for round 2 must reproduce the exact tokens seen during training
    assert full[:len(prompt)] == prompt
