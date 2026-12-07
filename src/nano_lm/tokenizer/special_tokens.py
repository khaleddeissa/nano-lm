"""Special tokens. Their order defines their ids (0..15) and must never change."""

PAD = "<|pad|>"
EOS = "<|endoftext|>"          # document separator in pre-training
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"          # end of a chat turn == "stop generating"
THINK_START = "<think>"
THINK_END = "</think>"
TOOL_CALL_START = "<tool_call>"
TOOL_CALL_END = "</tool_call>"
RESERVED = [f"<|reserved_{i}|>" for i in range(8)]

SPECIAL_TOKENS = [PAD, EOS, IM_START, IM_END, THINK_START, THINK_END,
                  TOOL_CALL_START, TOOL_CALL_END, *RESERVED]

# Regex used to strip special markers when building plain text for tokenizer training.
SPECIAL_REGEX = r"<\|[a-z_0-9]+\|>|</?think>|</?tool_call>"
