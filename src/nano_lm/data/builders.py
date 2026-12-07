"""Assemble the full SFT corpus (docs/13, docs/15)."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Iterator

from .identity import generate_identity_conversations
from .records import Conversation
from .synthetic_qa import generate_skill_conversations
from .synthetic_reasoning import generate_reasoning_conversations
from .synthetic_tools import ALL_TOOL_NAMES, SCHEMAS, generate_tool_conversations


@dataclass
class SFTBuildConfig:
    smol_smoltalk: int = 60_000      # general chat, written for sub-1B models
    smoltalk: dict[str, int] = field(default_factory=dict)   # optional extra SmolTalk subsets {name: limit}
    metamathqa: int = 15_000
    gsm8k: bool = True
    skills: int = 90_000             # verifiable knowledge / grounded / honesty / exact-task data
    synthetic_tools: int = 30_000
    tool_max_distractors: int = 3    # extra, unneeded tools shown per sample (fewer = shorter prompts)
    synthetic_reasoning: int = 20_000
    identity: int = 1_000
    distractor_prob: float = 0.12    # chance a plain chat gets unrelated tools in its system prompt
    seed: int = 0


def add_distractor_tools(convs: Iterator[Conversation], prob: float, seed: int) -> Iterator[Conversation]:
    """Teaches "tools are available but not needed": the model must answer directly."""
    rng = random.Random(seed)
    for c in convs:
        if c.tools is None and rng.random() < prob:
            c.tools = [SCHEMAS[n] for n in rng.sample(ALL_TOOL_NAMES, rng.randint(1, 4))]
        yield c


def build_sft_conversations(cfg: SFTBuildConfig, use_hf: bool = True) -> Iterator[Conversation]:
    if use_hf:
        from . import sources as S

        def general() -> Iterator[Conversation]:
            if cfg.smol_smoltalk:
                print(f"[sft] smol-smoltalk (limit {cfg.smol_smoltalk})", flush=True)
                yield from S.iter_smol_smoltalk(cfg.smol_smoltalk, cfg.seed)
            for subset, limit in cfg.smoltalk.items():
                print(f"[sft] smoltalk/{subset} (limit {limit})", flush=True)
                yield from S.iter_smoltalk(subset, limit, cfg.seed)
        yield from add_distractor_tools(general(), cfg.distractor_prob, cfg.seed)
        if cfg.metamathqa:
            print(f"[sft] metamathqa (limit {cfg.metamathqa})", flush=True)
            yield from S.iter_metamathqa(cfg.metamathqa, cfg.seed)
        if cfg.gsm8k:
            print("[sft] gsm8k train", flush=True)
            yield from S.iter_gsm8k_train()
    yield from add_distractor_tools(iter(generate_skill_conversations(cfg.skills, cfg.seed)), cfg.distractor_prob, cfg.seed + 1)
    yield from generate_tool_conversations(cfg.synthetic_tools, cfg.seed, cfg.tool_max_distractors)
    yield from generate_reasoning_conversations(cfg.synthetic_reasoning, cfg.seed)
    yield from generate_identity_conversations(cfg.identity, cfg.seed)
