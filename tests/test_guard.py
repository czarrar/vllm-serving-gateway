"""One test per guard decision. No servers needed."""

from control.guard import MAX_PROMPT_CHARS, MAX_TOKENS, inspect


def ask(content="What is prefill?", **extra):
    return {"model": "texttinyllama", "messages": [{"role": "user", "content": content}], **extra}


def test_good_request_passes_with_default_max_tokens():
    g = inspect(ask())
    assert g.ok
    assert g.payload["max_tokens"] == MAX_TOKENS


def test_unknown_model_rejected():
    g = inspect({**ask(), "model": "gpt-5"})
    assert (g.ok, g.status, g.reason) == (False, 400, "model_not_allowed")


def test_missing_or_empty_messages_rejected():
    assert inspect({"model": "texttinyllama"}).reason == "no_messages"
    assert inspect({"model": "texttinyllama", "messages": []}).reason == "no_messages"


def test_bad_max_tokens_rejected():
    assert inspect(ask(max_tokens="lots")).reason == "bad_max_tokens"
    assert inspect(ask(max_tokens=0)).reason == "bad_max_tokens"


def test_null_max_tokens_gets_default():
    g = inspect(ask(max_tokens=None))
    assert g.ok and g.payload["max_tokens"] == MAX_TOKENS


def test_stream_rejected_for_now():
    assert inspect(ask(stream=True)).reason == "stream_not_supported"
    assert inspect(ask(stream=False)).ok


def test_high_max_tokens_capped_not_rejected():
    g = inspect(ask(max_tokens=9_999))
    assert g.ok and g.payload["max_tokens"] == MAX_TOKENS


def test_long_prompt_rejected():
    assert inspect(ask("x" * (MAX_PROMPT_CHARS + 1))).reason == "prompt_too_long"


def test_blank_prompt_rejected():
    assert inspect(ask("   ")).reason == "empty_prompt"


def test_text_parts_are_counted():
    parts = [{"type": "text", "text": "What is prefill?"}]
    assert inspect(ask(parts)).ok
