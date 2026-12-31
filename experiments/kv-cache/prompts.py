"""LongBench prompts, trimmed to an exact token budget for one model.

Pure functions: the tokenizer is passed in, so tests can use a fake one.
"""
from __future__ import annotations

import json
import re
import zipfile
from typing import Callable, Iterable

SETS = ("hotpotqa", "2wikimqa", "musique")

# LongBench's own prompt for its multi-document QA sets (dataset2prompt.json).
TEMPLATE = (
    "Answer the question based on the given passages. Only give me the answer "
    "and do not output any other words.\n\nThe following are given passages.\n"
    "{context}\n\nAnswer the question based on the given passages. Only give me "
    "the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:"
)

_WORD = re.compile(r"\S+")


def load_pool(zip_path: str, sets: Iterable[str] = SETS) -> list[dict]:
    """All rows of the chosen sets from LongBench's data.zip, in file order."""
    pool = []
    with zipfile.ZipFile(zip_path) as z:
        for name in sets:
            with z.open(f"data/{name}.jsonl") as f:
                for line in f:
                    row = json.loads(line)
                    pool.append({"id": f"{name}/{row['_id']}", "input": row["input"],
                                 "context": row["context"]})
    return pool


def word_ends(text: str) -> list[int]:
    """Character offset just past each whitespace-separated word."""
    return [m.end() for m in _WORD.finditer(text)]


def fit(item: dict, count: Callable[[str], int], budget: int,
        min_fill: float = 0.98) -> dict | None:
    """Keep a start of the context (whole words, original spacing) whose full
    prompt counts at most `budget` tokens, as long as the search can find.

    `count(user_text)` returns the token count the server will see, chat
    template included. Returns None if even an empty context is over budget,
    or if the result is under `min_fill` of the budget (the prompt is too
    short to stand for a chat of this length).
    """
    ctx = item["context"]
    ends = word_ends(ctx)

    def build(n_words: int) -> str:
        cut = ctx[: ends[n_words - 1]] if n_words else ""
        return TEMPLATE.format(context=cut, input=item["input"])

    if count(build(0)) > budget:
        return None
    full = count(build(len(ends)))
    if full <= budget:
        if full < min_fill * budget:
            return None
        return {"id": item["id"], "prompt": build(len(ends)), "prompt_tokens": full}

    lo, hi = 0, len(ends)  # build(lo) fits, build(hi) does not
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if count(build(mid)) <= budget:
            lo = mid
        else:
            hi = mid
    text = build(lo)
    tokens = count(text)
    if tokens < min_fill * budget:
        return None
    return {"id": item["id"], "prompt": text, "prompt_tokens": tokens}


def make_counter(tokenizer, template_kwargs: dict | None = None) -> tuple[
        Callable[[str], int], Callable[[str], str]]:
    """Return (count, render) for a Hugging Face tokenizer.

    render(user_text) is the chat-templated string sent to /v1/completions.
    count(user_text) is len(tokenizer(render(user_text)).input_ids), the same
    count vLLM's benchmark client and server use for a text prompt.

    Templates that write the BOS token themselves would get a second one when
    the server tokenizes with special tokens, so render() drops the template's
    copy when the tokenizer adds BOS on its own.
    """
    kwargs = template_kwargs or {}
    bos = getattr(tokenizer, "bos_token", None)
    adds_bos = bool(bos) and tokenizer("").input_ids[:1] == [tokenizer.bos_token_id]

    def render(user_text: str) -> str:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False, add_generation_prompt=True, **kwargs)
        if adds_bos and text.startswith(bos):
            text = text[len(bos):]
        return text

    def count(user_text: str) -> int:
        return len(tokenizer(render(user_text)).input_ids)

    return count, render
