import sampler
import vllm_log

# Lines built from vLLM v0.36.0's format strings (see vllm_log.py).
PROFILED = """
INFO 12-30 10:00:01 [gpu_model_runner.py:473] Model loading took 3.2104 GiB memory and 12.345678 seconds
INFO 12-30 10:00:20 [gpu_worker.py:906] Available KV cache memory: 16.8 GiB
INFO 12-30 10:00:20 [kv_cache_utils.py:1200] GPU KV cache size: 157,280 tokens, Maximum concurrency for 8,192 tokens per request: 19.20x
INFO 12-30 10:00:40 [gpu_model_runner.py:1296] Graph capturing finished in 18 secs, took 0.45 GiB
"""
PINNED = """
INFO 12-30 10:00:01 [gpu_model_runner.py:473] Model loading took 3.21 GiB memory and 12.3 seconds
INFO 12-30 10:00:20 [gpu_worker.py:800] Initial free memory 18.97 GiB, reserved 16.8 GiB memory for KV Cache as specified by kv_cache_memory_bytes config and skipped memory profiling. This does not respect the gpu_memory_utilization config.
INFO 12-30 10:00:20 [kv_cache_utils.py:1200] GPU KV cache size: 157,280 tokens, Maximum concurrency for 8,192 tokens per request: 19.20x
"""


def test_parse_profiled_log():
    assert vllm_log.parse(PROFILED) == {
        "kv_cache_gib": 16.8, "kv_cache_tokens": 157280, "max_concurrency": 19.2,
        "weights_gib": 3.2104, "cuda_graph_gib": 0.45}


def test_parse_pinned_log_reads_reserved_line():
    p = vllm_log.parse(PINNED)
    assert p["kv_cache_gib"] == 16.8 and p["max_concurrency"] == 19.2


def test_per_chat_mib():
    assert vllm_log.per_chat_mib(vllm_log.parse(PROFILED)) == 16.8 * 1024 / 19.2
    assert vllm_log.per_chat_mib({}) is None


def test_parse_last_match_wins():
    p = vllm_log.parse(PROFILED + "\nINFO Available KV cache memory: 11.0 GiB\n")
    assert p["kv_cache_gib"] == 11.0


def test_parse_metrics_sums_and_marks_missing():
    text = """# HELP vllm:num_requests_running x
vllm:num_requests_running{engine="0",model_name="m"} 7.0
vllm:num_requests_waiting{engine="0",model_name="m"} 3.0
vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.42
vllm:num_preemptions_total{engine="0",model_name="m"} 0.0
"""
    r = sampler.parse_metrics(text)
    assert r["running"] == 7.0 and r["waiting"] == 3.0 and r["kv_cache_usage"] == 0.42
    assert r["preemptions_total"] == 0.0
    assert r["generation_tokens_total"] is None


def test_attention_backends_and_flashinfer_flag():
    log = """FlashInfer kernels are disabled: flashinfer-cubin is not installed
(EngineCore pid=66) INFO 12-30 17:40:25 [utils.py:486]   layer     | count | backend                  | modules
(EngineCore pid=66) INFO 12-30 17:40:25 [utils.py:486]   attention |    13 | SHORT_CONV_ATTN          | model.layers.[0-12].conv
(EngineCore pid=66) INFO 12-30 17:40:25 [utils.py:486]   attention |    11 | FLASH_ATTN               | model.layers.[13-23].self_attn.attn
(EngineCore pid=66) INFO 12-30 17:40:25 [utils.py:486]   linear    |   214 | unquantized [w=bfloat16] | x
"""
    assert vllm_log.attention_backends(log) == "SHORT_CONV_ATTN x13, FLASH_ATTN x11"
    assert vllm_log.flashinfer_disabled(log) and not vllm_log.flashinfer_disabled("")
