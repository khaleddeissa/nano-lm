# 01 · Tokenization

Neural networks consume integers, not text. A **tokenizer** splits text into pieces ("tokens") and maps each to an id.
Code: `src/nano_lm/tokenizer/tokenizer.py`, `special_tokens.py`.

## Why not characters or words?
* Characters: sequences get very long (attention cost grows with length²) and each step carries little meaning.
* Words: the vocabulary explodes and any unseen word ("transformerize") is impossible.
* **Subwords (BPE)**: common words are one token, rare words are a few tokens, *anything* is representable.

## Byte-pair encoding in one paragraph
Start with a vocabulary of single symbols. Count which adjacent pair occurs most often in the training corpus, **merge** it
into a new symbol, and repeat until the vocabulary has the desired size (32,000 here).
"low lower lowest" → `l o w` → merge `(l,o)`→`lo` → `(lo,w)`→`low` → … Encoding applies the learned merges in order.

**Byte-level:** the starting symbols are the 256 possible *bytes*, not Unicode characters. So there is no "unknown token":
emoji, Arabic, code — everything decomposes to bytes (this is GPT-2/Llama-3 style).

## Pre-tokenization (the regex)
Before BPE, text is split by a regex so merges never cross word boundaries (`SPLIT_PATTERN` in `tokenizer.py`): contractions,
letter runs with an optional leading symbol, punctuation runs, newlines, whitespace.
**Digits are split one by one** (`\p{N}`): `1234` → `1 2 3 4`. Llama-3 groups up to 3 digits; Llama-2/SmolLM split singly.
For a tiny model, single digits make arithmetic far easier (the model sees the same digit tokens in every number).

## Vocabulary size is a trade-off
Embedding table = `vocab × dim` = 32,000 × 768 = **24.6M parameters — a quarter of nano-100m**. Bigger vocab → shorter
sequences but more parameters (and a bigger softmax). Llama 3 uses 128k, but it has 8B+ parameters to spend.
Small models prefer 16k–50k.

## Special tokens (ids are fixed: `special_tokens.py`)

| id | token | purpose |
|---|---|---|
| 0 | `<\|pad\|>` | padding in SFT batches (never trained on) |
| 1 | `<\|endoftext\|>` | document separator in pre-training |
| 2 / 3 | `<\|im_start\|>` / `<\|im_end\|>` | start / end of one chat message; `im_end` = "stop generating" |
| 4 / 5 | `<think>` / `</think>` | reasoning block |
| 6 / 7 | `<tool_call>` / `</tool_call>` | a function call |
| 8–15 | `<\|reserved_i\|>` | spare slots for future features (never sampled) |

Making these **single tokens** is important: the model can emit "I'm starting a tool call" with one decision, and the streaming
parser ([10](10_inference_sampling_streaming.md)) can detect them *exactly* by id instead of fuzzy text matching.
They are added tokens, so `tokenizer.encode("<think>")` returns one id, and the tokenizer is trained on text with these
markers *removed* (they are never "learned" as merges).

## Streaming and half-characters
One emoji may be 4 bytes spread across 2–3 tokens. Decoding a prefix would print `�`. `StreamDecoder` buffers token ids and
only emits text once it no longer ends in `�` (byte-level decoding is context-free, so buffering never changes the result).

## Reproducibility
`NanoTokenizer.fingerprint` hashes the whole tokenizer. Data prep stores it; training and resuming refuse to run if it differs —
a mismatched tokenizer silently produces garbage.

## Try it
```python
from nano_lm import NanoTokenizer
tok = NanoTokenizer.load("data/tokenizer.json")
ids = tok.encode("Total: 1234 + 5678")
print(ids, [tok.decode([i]) for i in ids])
```
