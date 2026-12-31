import importlib

import vllm_log

g = importlib.import_module("06_gemma_arms")


def test_every_arm_has_a_runner_and_a_unique_config():
    import modal_app
    ids = {g.config_id(a, 8192) for a in g.ARMS.values()}
    assert len(ids) == len(g.ARMS)
    assert all(a["image"] in modal_app.RUNNERS for a in g.ARMS.values())


def test_config_changes_with_chunk_and_checkpoint_not_with_name():
    a = g.ARMS["fast-prefill"]
    assert g.config_id(a, 8192) != g.config_id(a, 4096)
    assert g.config_id(a, 8192) != g.config_id(g.ARMS["w4a16+fast-prefill"], 8192)
    assert g.config_id(dict(a), 8192) == g.config_id(a, 8192)


def test_suites():
    assert [p["name"] for p in g.points(216, [16, 64, 160])] == [
        "check-c8", "fill-216", "long-c16", "long-c64", "long-c160"]
    assert [p["name"] for p in g.points(216, [], "screen")] == ["check-c8", "long-c16", "long-c64"]
    assert [p["name"] for p in g.points(216, [], "quant")] == [
        "check-c8", "short-c1", "short-c16", "long-c64"]


def test_graph_settings_last_lines_win():
    log = ("'cudagraph_mode': <CUDAGraphMode.FULL_AND_PIECEWISE: (2, 1)>, "
           "'cudagraph_capture_sizes': [1, 2, 4, 8, 16], 'max_cudagraph_capture_size': 16\n"
           "Graph capturing finished in 35 secs, took 3.95 GiB\n"
           "Graph capturing finished in 7 secs, took 3.65 GiB\n"
           "CUDA graph pool memory: 3.65 GiB (actual), 4.05 GiB (estimated), difference: 0.4 GiB\n"
           "init engine (profile, create kv cache, warmup model) took 126.95 s (compilation: 52.46 s)\n")
    got = vllm_log.graph_settings(log)
    assert got == {"graph_pool_actual_gib": 3.65, "graph_pool_est_gib": 4.05,
                   "capture_sizes_n": 5, "capture_size_max": 16,
                   "cudagraph_mode": "FULL_AND_PIECEWISE", "graph_capture_secs": 42.0,
                   "init_engine_secs": 126.95, "compile_secs": 52.46}


def test_env_changes_config_only_when_set():
    a = g.ARMS["fast-prefill"]
    assert g.config_id(a, 8192) == "543d2a28"  # unchanged by the env field
    b = {**a, "env": {"VLLM_USE_FLASHINFER_SAMPLER": "0"}}
    assert g.config_id(b, 8192) != g.config_id(a, 8192)
