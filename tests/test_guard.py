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
    for bad in ("lots", 0, True, False, float("inf"), float("nan")):
        assert inspect(ask(max_tokens=bad)).reason == "bad_max_tokens"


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


def test_one_answer_only():
    for ok in (None, 1):
        g = inspect(ask(n=ok))
        assert g.ok and g.payload["n"] == ok  # passed on as sent
    for bad in (0, 2, 8, "x", "1", 1.0, True):
        g = inspect(ask(n=bad))
        assert (g.ok, g.status, g.reason) == (False, 400, "n_not_supported")


def test_max_completion_tokens_wins_over_max_tokens():
    # vLLM obeys max_completion_tokens when both are set, so the guard does too.
    assert inspect(ask(max_tokens=10, max_completion_tokens=200)).payload["max_tokens"] == 200
    assert inspect(ask(max_tokens=200, max_completion_tokens=10)).payload["max_tokens"] == 10


def test_max_completion_tokens_is_capped_and_removed():
    for body in (ask(max_completion_tokens=9_999), ask(max_tokens=10, max_completion_tokens=9_999)):
        g = inspect(body)
        assert g.ok and g.payload["max_tokens"] == MAX_TOKENS
        assert "max_completion_tokens" not in g.payload


def test_null_max_completion_tokens_falls_back_to_max_tokens():
    g = inspect(ask(max_tokens=20, max_completion_tokens=None))
    assert g.ok and g.payload["max_tokens"] == 20
    assert "max_completion_tokens" not in g.payload
    assert inspect(ask(max_completion_tokens=None)).payload["max_tokens"] == MAX_TOKENS


def test_bad_max_completion_tokens_rejected():
    for bad in ("lots", 0, -5, True, float("inf")):
        g = inspect(ask(max_tokens=10, max_completion_tokens=bad))
        assert g.reason == "bad_max_tokens"
        assert "max_completion_tokens" in g.message


def test_bad_max_tokens_ignored_when_max_completion_tokens_wins():
    g = inspect(ask(max_tokens="lots", max_completion_tokens=30))
    assert g.ok and g.payload["max_tokens"] == 30


def test_n_is_checked_before_the_output_limit():
    assert inspect(ask(n=2, max_tokens="lots")).reason == "n_not_supported"
