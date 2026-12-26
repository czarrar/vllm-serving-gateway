"""The real TinyLlama tokenizer (downloads about 2 MB the first time)."""

import pytest

tokens = pytest.importorskip("control.tokens")


@pytest.fixture(scope="module")
def count():
    counter = tokens.load_counter()
    if counter is tokens.rough_count:
        pytest.skip("tokenizer could not be loaded (offline?)")
    return counter


def test_failed_load_falls_back_to_rough_count():
    assert tokens.load_counter("no-such-org/no-such-tokenizer") is tokens.rough_count


def test_chat_template_markers_are_counted(count):
    question = [{"role": "user", "content": "What is prefill?"}]
    with_system = [{"role": "system", "content": "You answer from the course notes."}, *question]
    assert count(question) < count(with_system)
    assert count(with_system) == 35  # checked by hand on 12-26; confirm against vLLM's usage.prompt_tokens


def test_text_parts_count_like_plain_strings(count):
    plain = [{"role": "user", "content": "What is prefill?"}]
    parts = [{"role": "user", "content": [{"type": "text", "text": "What is prefill?"}]}]
    assert count(plain) == count(parts)
