import pytest

from nano_lm.tokenizer import NanoTokenizer

CORPUS = [
    "The quick brown fox jumps over the lazy dog. 0123456789 café naïve 你好 🙂",
    'def add(a, b):\n    return a + b  # {"name": "calculator", "arguments": {"expression": "2+2"}}',
    "What is the capital of France? Paris is the capital of France. Tokyo, Cairo, Rome.",
    "You are a helpful assistant. Answer briefly. Use the tools when needed.",
] * 200


@pytest.fixture(scope="session")
def tok():
    return NanoTokenizer.train(CORPUS, vocab_size=600, show_progress=False)
