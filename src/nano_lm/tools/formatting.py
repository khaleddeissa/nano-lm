"""How a tool result is written into a `tool` message (shared by runtime and training data)."""
from __future__ import annotations

import json
from typing import Any


def format_tool_response(name: str, result: Any = None, error: str | None = None) -> str:
    payload = {"name": name, "error": error} if error is not None else {"name": name, "result": result}
    return json.dumps(payload, ensure_ascii=False)
