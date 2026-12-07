import json

import pytest

from nano_lm.chat import ToolCall
from nano_lm.tools import ToolRegistry, builtin_registry, calculator, demo_registry, unit_converter


def test_calculator_basic():
    assert calculator("(12 + 8) * 3 / 4") == 15
    assert calculator("10/4") == 2.5
    assert calculator("2^10") == 1024
    assert calculator("1,234 * 2") == 2468


@pytest.mark.parametrize("bad", ["__import__('os').system('ls')", "2**1000", "abs(-1)", "a+1", "1/0"])
def test_calculator_rejects_unsafe_or_invalid(bad):
    with pytest.raises(Exception):
        calculator(bad)


def test_unit_converter():
    assert unit_converter(5, "miles", "kilometers") == 8.0467
    assert unit_converter(100, "celsius", "fahrenheit") == 212.0
    with pytest.raises(ValueError):
        unit_converter(1, "kg", "km")


def test_registry_schema_and_execute():
    reg = builtin_registry()
    names = [s["function"]["name"] for s in reg.schemas()]
    assert names == ["calculator", "unit_converter", "get_current_time"]
    out = json.loads(reg.execute(ToolCall("calculator", {"expression": "6*7"})))
    assert out == {"name": "calculator", "result": 42}


def test_registry_never_raises():
    reg = builtin_registry()
    assert "error" in json.loads(reg.execute(ToolCall("calculator", {"expression": "1/0"})))
    assert "error" in json.loads(reg.execute(ToolCall("nope", {})))
    assert "error" in json.loads(reg.execute(ToolCall("calculator", {"wrong_arg": 1})))


def test_decorator_registration_builds_schema():
    reg = ToolRegistry()

    @reg.tool()
    def greet(name: str, times: int = 1) -> str:
        """Say hello.

        Args:
            name: Who to greet.
            times: How many times.
        """
        return (f"hi {name} " * times).strip()

    s = reg.schemas()[0]["function"]
    assert s["parameters"]["required"] == ["name"]
    assert s["parameters"]["properties"]["times"]["type"] == "integer"
    assert s["parameters"]["properties"]["name"]["description"] == "Who to greet."


def test_demo_tools_are_deterministic():
    reg = demo_registry()
    a = reg.execute(ToolCall("get_weather", {"city": "Paris"}))
    assert a == reg.execute(ToolCall("get_weather", {"city": "Paris"}))
    assert "Paris is the capital of France" in reg.execute(ToolCall("web_search", {"query": "capital of France"}))
