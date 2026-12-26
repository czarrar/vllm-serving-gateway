"""Guard: reject requests that should never reach the GPU.

Adapted from the instructor's Class 6 guardrails (jigglypuff-code
class6/app/guardrails.py, inspect()). Same limits, reason codes and order.
Changes from hers:
- text only: no vision checks
- one served model, read from SERVED_MODEL, instead of an allowlist
- only `messages`: no `prompt` field, no `max_new_tokens` alias
- new checks: `no_messages`, and `stream_not_supported` until the gateway streams
- no tenant field yet; that arrives with admission
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

MAX_TOKENS = 512          # most tokens one request may generate
MAX_PROMPT_CHARS = 8_000  # rough length cap, checked before any tokenizing


@dataclass(frozen=True)
class Guard:
    ok: bool
    status: int = 200
    reason: str = "ok"
    message: str = ""
    payload: dict = field(default_factory=dict)


def served_model() -> str:
    return os.environ.get("SERVED_MODEL", "texttinyllama")


def inspect(payload: dict) -> Guard:
    """Return ok=True with a cleaned copy of the request, or the reason to reject it."""
    body = dict(payload)

    model = str(body.get("model") or "")
    if model != served_model():
        return Guard(False, 400, "model_not_allowed", f"model {model!r} is not served here")

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return Guard(False, 400, "no_messages", "messages must be a non-empty list")

    if body.get("stream") is True:
        return Guard(False, 400, "stream_not_supported", "set stream to false; streaming comes later")

    tokens = body.get("max_tokens")
    if tokens is None:  # missing or null: use the cap as the default
        tokens = MAX_TOKENS
    try:
        n = int(tokens)
    except (TypeError, ValueError):
        return Guard(False, 400, "bad_max_tokens", "max_tokens must be an integer")
    if n <= 0:
        return Guard(False, 400, "bad_max_tokens", "max_tokens must be > 0")
    body["max_tokens"] = min(n, MAX_TOKENS)  # too high is capped, not rejected

    text = message_text(messages)
    if len(text) > MAX_PROMPT_CHARS:
        return Guard(False, 400, "prompt_too_long", f"prompt is over {MAX_PROMPT_CHARS} characters")
    if not text.strip():
        return Guard(False, 400, "empty_prompt", "prompt has no text")

    return Guard(True, payload=body)


def message_text(messages: list) -> str:
    """All message text joined, from plain strings or OpenAI-style text parts."""
    parts: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text") or ""))
    return "\n".join(parts)
