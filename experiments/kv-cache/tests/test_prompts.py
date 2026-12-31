import io
import json
import zipfile

import prompts


def words(text: str) -> int:
    """Fake tokenizer: one token per word."""
    return len(text.split())


def item(n_words: int, question: str = "who?") -> dict:
    ctx = "\n".join(f"Passage {i}:\n" + " ".join(f"w{i}_{j}" for j in range(10))
                    for i in range(n_words // 10))
    return {"id": "x/1", "set": "x", "input": question, "context": ctx}


OVERHEAD = words(prompts.TEMPLATE.format(context="", input="who?"))


def test_fit_hits_budget_exactly_with_one_token_per_word():
    r = prompts.fit(item(500), words, OVERHEAD + 123)
    assert r["prompt_tokens"] == OVERHEAD + 123
    assert words(r["prompt"]) == OVERHEAD + 123


def test_fit_keeps_original_spacing_and_question():
    r = prompts.fit(item(100), words, OVERHEAD + 15)
    assert "Passage 0:\nw0_0" in r["prompt"]
    assert r["prompt"].endswith("Question: who?\nAnswer:")


def test_fit_full_context_fits_and_is_close_enough():
    it = item(100)
    full = words(prompts.TEMPLATE.format(context=it["context"], input="who?"))
    r = prompts.fit(it, words, full)
    assert r["prompt_tokens"] == full


def test_fit_drops_prompts_too_short_for_the_budget():
    assert prompts.fit(item(100), words, 10_000) is None
    assert prompts.fit(item(100), words, 10_000, min_fill=0.0) is not None


def test_fit_drops_when_template_alone_is_over_budget():
    assert prompts.fit(item(100), words, OVERHEAD - 1) is None


def test_fit_never_exceeds_budget_with_uneven_tokens():
    def chars(text):  # roughly 1 token per 4 characters
        return len(text) // 4
    it = item(2000)
    for budget in (200, 333, 777):
        r = prompts.fit(it, chars, budget)
        assert r["prompt_tokens"] <= budget
        assert r["prompt_tokens"] >= budget - 10


def test_load_pool_reads_sets_in_order(tmp_path):
    zpath = tmp_path / "data.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        for name in prompts.SETS:
            rows = [{"_id": f"{name}{i}", "input": "q", "context": "c"} for i in range(2)]
            z.writestr(f"data/{name}.jsonl", "\n".join(json.dumps(r) for r in rows))
    pool = prompts.load_pool(str(zpath))
    assert [p["id"] for p in pool[:3]] == ["hotpotqa/hotpotqa0", "hotpotqa/hotpotqa1",
                                           "2wikimqa/2wikimqa0"]
    assert len(pool) == 6


class BosTok:
    """Template writes <s>; tokenizing adds <s> again (like Llama 3.2 or Gemma)."""
    bos_token, bos_token_id = "<s>", 1

    def apply_chat_template(self, msgs, tokenize, add_generation_prompt, **kw):
        return "<s><user> " + msgs[0]["content"] + " <assistant>"

    def __call__(self, text):
        class R:
            input_ids = [1] + [2] * len(text.split())
        return R()


def test_make_counter_drops_the_templates_extra_bos():
    count, render = prompts.make_counter(BosTok())
    assert render("a b") == "<user> a b <assistant>"
    assert count("a b") == 1 + 4


def test_make_counter_counts_rendered_text():
    class Tok:
        def apply_chat_template(self, msgs, tokenize, add_generation_prompt, **kw):
            assert kw == {"enable_thinking": False}
            return "<user> " + msgs[0]["content"] + " <assistant>"

        def __call__(self, text):
            class R:
                input_ids = text.split()
            return R()

    count, render = prompts.make_counter(Tok(), {"enable_thinking": False})
    assert render("a b") == "<user> a b <assistant>"
    assert count("a b") == 4
