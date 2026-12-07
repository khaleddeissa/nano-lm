"""Train the 32k byte-level BPE tokenizer: `python -m scripts.train_tokenizer --out data/tokenizer.json`."""
from __future__ import annotations

import argparse
import itertools
import json
import re
from pathlib import Path

from nano_lm.chat import render_text
from nano_lm.data import (generate_identity_conversations, generate_reasoning_conversations,
                          generate_skill_conversations, generate_tool_conversations)
from nano_lm.data.sources import mixed_text_stream
from nano_lm.tokenizer import NanoTokenizer
from nano_lm.tokenizer.special_tokens import SPECIAL_REGEX

SPECIAL_RE = re.compile(SPECIAL_REGEX)


def chat_like_texts(n: int, seed: int):
    """Chat/tool/JSON-looking text (special markers removed -- they are added tokens, not learned)."""
    convs = (generate_tool_conversations(n // 3, seed) + generate_reasoning_conversations(n // 4, seed)
             + generate_skill_conversations(n // 2, seed) + generate_identity_conversations(n // 10, seed))
    for c in convs:
        yield SPECIAL_RE.sub("\n", render_text(c.messages, c.tools, c.thinking))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/tokenizer.json")
    ap.add_argument("--vocab_size", type=int, default=32000)
    ap.add_argument("--num_docs", type=int, default=250_000, help="web/textbook documents to learn from")
    ap.add_argument("--max_chars", type=int, default=4000, help="truncate each document (speed)")
    ap.add_argument("--chat_samples", type=int, default=30_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--offline", action="store_true", help="smoke-test mode: synthetic text only, no downloads")
    a = ap.parse_args()

    def corpus():
        yield from chat_like_texts(a.chat_samples, a.seed)
        if a.offline:
            return
        for _, text in itertools.islice(mixed_text_stream(seed=a.seed), a.num_docs):
            yield text[:a.max_chars]

    tok = NanoTokenizer.train(corpus(), vocab_size=a.vocab_size)
    tok.save(a.out)
    sample = "Hello, café! 12345 <tool_call>{\"name\": \"calculator\"}</tool_call>"
    assert tok.decode(tok.encode("Hello café 12345")) == "Hello café 12345"
    meta = {"vocab_size": tok.vocab_size, "fingerprint": tok.fingerprint,
            "avg_tokens_for_sample": len(tok.encode(sample))}
    Path(a.out).with_name("tokenizer_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"saved {a.out}: {meta}")


if __name__ == "__main__":
    main()
