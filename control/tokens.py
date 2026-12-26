"""Count prompt tokens the way vLLM will: apply the model's chat template, then tokenize.

The guard only counts characters. Admission needs real tokens, because each
token of prompt (and of output) takes KV memory on the worker.
"""

from __future__ import annotations

import logging
import os
from typing import Callable

from transformers import AutoTokenizer

from control.guard import message_text

TOKENIZER = os.environ.get("TOKENIZER", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
_log = logging.getLogger(__name__)


def rough_count(messages: list) -> int:
    """About 4 characters per token. The instructor's Class 6 estimate (types.py)."""
    return max(16, len(message_text(messages)) // 4)


def load_counter(name: str = TOKENIZER) -> Callable[[list], int]:
    """Load the tokenizer once and return count(messages) -> number of prompt tokens.

    If the tokenizer can't be loaded (no network and no cached copy), fall back
    to rough_count() so the gateway still starts, and log a warning.
    """
    try:
        tok = AutoTokenizer.from_pretrained(name)
    except Exception as exc:  # network, missing repo, bad cache
        _log.warning("tokenizer %s failed to load (%s); using rough_count()", name, exc)
        return rough_count

    def count(messages: list) -> int:
        # The chat template wants plain-string content, so flatten any text parts first.
        plain = [{"role": m.get("role"), "content": message_text([m])} for m in messages if isinstance(m, dict)]
        prompt = tok.apply_chat_template(plain, tokenize=False, add_generation_prompt=True)
        # The template already adds its own markers, so no extra special tokens.
        return len(tok(prompt, add_special_tokens=False)["input_ids"])

    return count
