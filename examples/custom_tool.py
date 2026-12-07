"""Give the model your own tool. It only needs a Python function with type hints and a docstring.

python -m examples.custom_tool --checkpoint artifacts/sft/model_fp16.safetensors --tokenizer artifacts/tokenizer.json
"""
import argparse

from nano_lm import AgentInput, Message, NanoAgent, NanoEngine, SamplingParams, ToolRegistry

registry = ToolRegistry()


@registry.tool()
def roll_dice(sides: int = 6) -> int:
    """Roll a die and return the result.

    Args:
        sides: Number of sides on the die.
    """
    import random
    return random.randint(1, sides)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer", required=True)
    a = ap.parse_args()
    agent = NanoAgent(NanoEngine.from_checkpoint(a.checkpoint, a.tokenizer), registry)
    print(registry.schemas()[0])   # this JSON is exactly what the model sees in its system prompt
    out = agent.run(AgentInput([Message.user("Roll a 20-sided die for me.")], sampling=SamplingParams(temperature=0.3)))
    print(out.message.content, out.warnings)


if __name__ == "__main__":
    main()
