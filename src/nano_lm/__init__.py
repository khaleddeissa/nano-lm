"""nano-lm: a tiny, readable LLM that mimics modern architectures. Built for learning."""
from .agent import AgentEvent, AgentInput, AgentOutput, HistoryCompactor, NanoAgent, Usage
from .chat import Message, ToolCall
from .config import ModelConfig, get_config
from .inference import NanoEngine, PromptCache, SamplingParams
from .model import NanoLM, load_model
from .tokenizer import NanoTokenizer
from .tools import ToolRegistry, builtin_registry, demo_registry, web_search_registry

__version__ = "0.1.0"

__all__ = [
    "AgentEvent",
    "AgentInput",
    "AgentOutput",
    "HistoryCompactor",
    "Message",
    "ModelConfig",
    "NanoAgent",
    "NanoEngine",
    "NanoLM",
    "NanoTokenizer",
    "PromptCache",
    "SamplingParams",
    "ToolCall",
    "ToolRegistry",
    "Usage",
    "builtin_registry",
    "demo_registry",
    "get_config",
    "load_model",
    "web_search_registry",
]
