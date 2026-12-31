import csv

import modal_app


def test_models_yaml_is_consistent():
    ms = modal_app.models()
    assert len(ms) == 15 and sum(m["picked"] for m in ms) == 6
    for m in ms:
        p = m["post"]
        assert int(p["cache_left_gib"] * 1024 / p["mib_per_8k_chat"]) == p["chats_8k"], m["name"]
        assert len(m["revision"]) == 40


def test_serve_cmd_modes():
    m = modal_app.get_model("Qwen3 1.7B")
    pinned = modal_app.serve_cmd(m, "/snap", "pinned")
    assert pinned[pinned.index("--kv-cache-memory-bytes") + 1] == str(int(16.8 * 2**30))
    assert "--no-enable-extensible-kv-cache" in pinned and "--gpu-memory-utilization" not in pinned
    profiled = modal_app.serve_cmd(m, "/snap", "profiled")
    assert profiled[profiled.index("--gpu-memory-utilization") + 1] == "0.9"


def test_upsert_csv_replaces_and_sorts_numbers(tmp_path):
    path = tmp_path / "t.csv"
    modal_app.upsert_csv(path, [{"model": "a", "c": 16, "v": 1}, {"model": "a", "c": 4, "v": 1}],
                         ("model", "c"))
    modal_app.upsert_csv(path, [{"model": "a", "c": 16, "v": 2, "extra": "x"}], ("model", "c"))
    rows = list(csv.DictReader(path.open()))
    assert [(r["c"], r["v"]) for r in rows] == [("4", "1"), ("16", "2")]
    assert rows[1]["extra"] == "x"


def test_capacity_for_prefers_ready_pinned_then_profiled(tmp_path, monkeypatch):
    monkeypatch.setattr(modal_app, "HERE", tmp_path)
    path = tmp_path / "results" / "capacity.csv"
    rows = [{"model": "A", "mode": "pinned", "status": "failed", "max_concurrency_8k": "9.5",
             "kv_cache_tokens": "1"},
            {"model": "A", "mode": "profiled", "status": "ready", "max_concurrency_8k": "19.9",
             "kv_cache_tokens": "163000"},
            {"model": "B", "mode": "pinned", "status": "ready", "max_concurrency_8k": "2.6",
             "kv_cache_tokens": "21300"}]
    modal_app.upsert_csv(path, rows, ("model", "mode"))
    assert modal_app.capacity_for("A") == {"mode": "profiled", "max_concurrency": 19,
                                           "kv_cache_tokens": 163000}
    assert modal_app.capacity_for("B")["mode"] == "pinned"
    assert modal_app.capacity_for("C") is None


def test_serve_cmd_batched_tokens():
    m = modal_app.get_model("Qwen3 1.7B")
    assert "--max-num-batched-tokens" not in modal_app.serve_cmd(m, "/snap", "pinned")
    cmd = modal_app.serve_cmd(m, "/snap", "profiled", 8192)
    assert cmd[cmd.index("--max-num-batched-tokens") + 1] == "8192"


def test_resolve_points_sizes_max_from_startup():
    startup = {"max_concurrency": 89.48, "kv_cache_tokens": 733005}
    fill = [{"name": "fill-216", "prompts": "long", "num_prompts": 216, "concurrency": None},
            {"name": "fill-max", "prompts": "long", "num_prompts": "max", "concurrency": None,
             "at_max": True}]
    assert [(p["name"], p["num_prompts"]) for p in modal_app.resolve_points(fill, startup)] == [
        ("fill-216", 216), ("fill-89", 89)]
    assert "at_max" not in modal_app.resolve_points(fill, startup)[1]

    decode = [{"name": f"long-c{c}", "prompts": "long", "num_prompts": max(3 * c, 16),
               "concurrency": c} for c in (16, 64, 128)]
    decode.append({"name": "long-cmax", "prompts": "long", "num_prompts": None,
                   "concurrency": "max", "at_max": True})
    got = modal_app.resolve_points(decode, startup)
    assert [(p["name"], p["num_prompts"], p["concurrency"]) for p in got] == [
        ("long-c16", 48, 16), ("long-c64", 192, 64), ("long-c89", 267, 89)]

    short = [{"name": "short-cmax", "prompts": "short", "num_prompts": None,
              "concurrency": "max", "at_max": True}]
    assert modal_app.resolve_points(short, startup)[0]["concurrency"] == 512


def test_resolve_points_drops_repeats_and_keeps_fixed_without_startup():
    pts = [{"name": "long-c64", "prompts": "long", "num_prompts": 192, "concurrency": 64},
           {"name": "long-cmax", "prompts": "long", "num_prompts": None, "concurrency": "max",
            "at_max": True}]
    assert len(modal_app.resolve_points(pts, {"max_concurrency": 64.2})) == 1
    assert modal_app.resolve_points(pts, {}) == pts[:1]


def test_serve_cmd_extra_args_go_last():
    m = modal_app.get_model("Gemma 4 E2B")
    cmd = modal_app.serve_cmd(m, "/snap", "profiled", 8192, ["--kv-sharing-fast-prefill"])
    assert cmd.index("--kv-sharing-fast-prefill") > cmd.index("--max-num-batched-tokens")
    assert modal_app.serve_cmd(m, "/snap", "profiled") == modal_app.serve_cmd(m, "/snap", "profiled", None, [])


def test_resolve_points_keeps_fixed_levels_above_startup_max():
    pts = [{"name": "long-c160", "prompts": "long", "num_prompts": 480, "concurrency": 160,
            "fixed": True},
           {"name": "long-c64", "prompts": "long", "num_prompts": 192, "concurrency": 64}]
    got = modal_app.resolve_points(pts, {"max_concurrency": 62.76})
    assert [(p["name"], p["concurrency"]) for p in got] == [("long-c160", 160)]
    assert "fixed" not in got[0]


def test_arm_runners_and_patch_exist():
    assert set(modal_app.RUNNERS) == {"base", "flashinfer", "ple", "fi-ple"}
    text = modal_app.PLE_PATCH.read_text()
    assert "vllm/model_executor/models/gemma4.py" in text and "embed_tokens_per_layer" in text
