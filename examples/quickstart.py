"""Chat with a trained checkpoint: non-streaming, streaming, tools, thinking, prompt-cache stats.

python -m examples.quickstart --checkpoint artifacts/sft/model_fp16.safetensors --tokenizer artifacts/tokenizer.json
"""
import argparse

from nano_lm import AgentInput, Message, NanoAgent, NanoEngine, SamplingParams, demo_registry


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer", required=True)
    a = ap.parse_args()

    engine = NanoEngine.from_checkpoint(a.checkpoint, a.tokenizer)
    agent = NanoAgent(engine, demo_registry())            # 11 demo tools; pass None for a plain chatbot
    sampling = SamplingParams(temperature=0.6, max_new_tokens=400)

    print("--- 1. non-streaming, thinking ON, with a tool ---")
    out = agent.run(AgentInput([Message.user("What is 1234 * 56?")], thinking=True, sampling=sampling))
    for m in out.new_messages:
        print(f"[{m.role}] reasoning={m.reasoning!r} content={m.content!r} calls={[c.name for c in m.tool_calls]}")
    print("usage:", out.usage)

    print("\n--- 2. streaming, thinking OFF ---")
    for ev in agent.run_stream(AgentInput([Message.user("Who wrote Romeo and Juliet?")], thinking=False, sampling=sampling)):
        if ev.type == "text":
            print(ev.text, end="", flush=True)
        elif ev.type == "done":
            print("\nusage:", ev.output.usage)

    print("\n--- 3. same long prompt twice: the second call reuses the prompt cache ---")
    for i in range(2):
        out = agent.run(AgentInput([Message.system("You are a pirate."), Message.user("Say hi.")], thinking=False, sampling=sampling))
        print(f"call {i + 1}: prompt={out.usage.prompt_tokens} cached={out.usage.cached_tokens}")


if __name__ == "__main__":
    main()
