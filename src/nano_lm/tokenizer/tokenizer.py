"""Byte-level BPE tokenizer built on the HF `tokenizers` library (docs/01)."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from . import special_tokens as st

# GPT-4 / Llama-3 style pre-tokenization regex, except digits are split one by one
# (Llama-2 / SmolLM style) because it makes arithmetic much easier for tiny models.
SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


class StreamDecoder:
    """Turns a stream of token ids into text deltas without emitting half characters.

    Byte-level BPE can split one UTF-8 character across several tokens. We buffer
    until the decoded text no longer ends with the replacement character.
    """

    def __init__(self, tokenizer: "NanoTokenizer") -> None:
        self.tok = tokenizer
        self.buf: list[int] = []

    def push(self, token_id: int) -> str:
        self.buf.append(token_id)
        text = self.tok.decode(self.buf)
        if text.endswith("\ufffd"):
            return ""
        self.buf = []
        return text

    def flush(self) -> str:
        text = self.tok.decode(self.buf) if self.buf else ""
        self.buf = []
        return text


class NanoTokenizer:
    def __init__(self, tk: Tokenizer) -> None:
        self.tk = tk
        ids = {t: tk.token_to_id(t) for t in st.SPECIAL_TOKENS}
        for i, t in enumerate(st.SPECIAL_TOKENS):
            if ids[t] != i:
                raise ValueError(f"Special token {t} has id {ids[t]}, expected {i}")
        self.pad_id = ids[st.PAD]
        self.eos_id = ids[st.EOS]
        self.im_start_id = ids[st.IM_START]
        self.im_end_id = ids[st.IM_END]
        self.think_start_id = ids[st.THINK_START]
        self.think_end_id = ids[st.THINK_END]
        self.tool_call_start_id = ids[st.TOOL_CALL_START]
        self.tool_call_end_id = ids[st.TOOL_CALL_END]
        self.reserved_ids = [ids[t] for t in st.RESERVED]

    # ---- construction -------------------------------------------------
    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int = 32000, show_progress: bool = True,
              length: int | None = None) -> "NanoTokenizer":
        tk = Tokenizer(models.BPE(unk_token=None))
        tk.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(SPLIT_PATTERN), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
        tk.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=st.SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            min_frequency=2,
            show_progress=show_progress,
        )
        tk.train_from_iterator(texts, trainer, length=length)
        return cls(tk)

    @classmethod
    def load(cls, path: str | Path) -> "NanoTokenizer":
        return cls(Tokenizer.from_file(str(path)))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.tk.save(str(path))

    # ---- use ----------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        return self.tk.get_vocab_size()

    @property
    def fingerprint(self) -> str:
        """Short hash identifying this exact tokenizer (checked when resuming / loading)."""
        return hashlib.sha256(self.tk.to_str().encode()).hexdigest()[:16]

    def encode(self, text: str) -> list[int]:
        return self.tk.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [e.ids for e in self.tk.encode_batch(texts, add_special_tokens=False)]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self.tk.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def stream_decoder(self) -> StreamDecoder:
        return StreamDecoder(self)
