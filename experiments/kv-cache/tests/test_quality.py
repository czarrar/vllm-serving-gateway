import importlib
import json
import zipfile

q = importlib.import_module("07_quality")


def test_normalize_answer_like_longbench():
    assert q.normalize_answer("The  Eiffel-Tower, in Paris!") == "eiffeltower in paris"
    assert q.normalize_answer("An apple a day") == "apple day"


def test_qa_f1_score():
    assert q.qa_f1_score("Paris", "paris") == 1.0
    assert q.qa_f1_score("the city of Paris", "Paris") == 0.5
    assert q.qa_f1_score("London", "Paris") == 0.0
    assert q.qa_f1_score("", "Paris") == 0.0
    p, r = 2 / 3, 1.0
    assert abs(q.qa_f1_score("John Smith Jr", "John Smith") - 2 * p * r / (p + r)) < 1e-12


def test_score_keeps_first_line_and_best_reference():
    assert q.score("\n\nParis\nbecause the passage says", ["London", "Paris"]) == 1.0
    assert q.score("London Paris", ["Paris"]) == 2 / 3
    assert q.score("x", []) == 0.0


def test_paired_bootstrap_brackets_mean():
    lo, hi = q.paired_bootstrap([1.0, 2.0, 3.0, 4.0] * 25)
    assert lo <= 2.5 <= hi
    assert q.paired_bootstrap([0.0] * 10) == (0.0, 0.0)


def test_load_answers(tmp_path):
    path = tmp_path / "data.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("data/hotpotqa.jsonl", json.dumps({"_id": "a", "answers": ["x"]}) + "\n"
                   + json.dumps({"_id": "b", "answers": ["y"]}) + "\n")
    assert q.load_answers(str(path), {"hotpotqa/b"}) == {"hotpotqa/b": ["y"]}


def test_summary_pairs_by_prompt():
    rows = lambda f1s, texts: [{"id": f"hotpotqa/{i}", "set": "long", "task": "hotpotqa",  # noqa: E731
                                "f1": f, "text": t} for i, (f, t) in enumerate(zip(f1s, texts))]
    md = q.summarize({"ref": rows([1.0, 0.0], ["a", "b"]), "other": rows([1.0, 1.0], ["a", "c"])}, "ref")
    assert "| long | all | other | 2 | 100.00 | +50.00 |" in md
    assert "1 of 2" in md


def test_every_default_arm_has_a_quality_runner():
    g = importlib.import_module("06_gemma_arms")
    for name in q.DEFAULT_ARMS.split(","):
        assert g.ARMS[name]["image"] in q.QUALITY_RUNNERS
