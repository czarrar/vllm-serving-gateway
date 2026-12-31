"""Pull the memory numbers out of a vLLM 0.36 startup log.

Format strings, from vLLM v0.36.0 (we start vLLM with --no-enable-extensible-kv-cache,
so the cache is sized once at startup):
  gpu_worker.py      "Available KV cache memory: %s GiB"                (profiled mode)
  gpu_worker.py      "... reserved %s GiB memory for KV Cache as specified by
                      kv_cache_memory_bytes config ..."                 (pinned mode)
  kv_cache_utils.py  "%s KV cache size: %s tokens, Maximum concurrency for %s tokens
                      per request: %.2fx"
  model_runner.py    "Model loading took %s GiB memory and %.6f seconds"
  model_runner.py    "Graph capturing finished in %.0f secs, took %.2f GiB"
"""
from __future__ import annotations

import re

_N = r"([\d.,]+)"
_PATTERNS = {
    "kv_cache_gib": [re.compile(rf"Available KV cache memory: {_N} GiB"),
                     re.compile(rf"reserved {_N} GiB memory for KV Cache")],
    "kv_cache_tokens": [re.compile(rf"KV cache size: {_N} tokens")],
    "max_concurrency": [re.compile(rf"Maximum concurrency for [\d,]+ tokens per request: {_N}x")],
    "weights_gib": [re.compile(rf"Model loading took {_N} GiB memory")],
    "cuda_graph_gib": [re.compile(r"Graph capturing finished in [\d.]+ secs, took ([\d.-]+) GiB")],
}


def parse(log: str) -> dict:
    """Last match of each line wins (a restart inside one log reports again)."""
    out = {}
    for key, pats in _PATTERNS.items():
        hits = [(m.start(), m.group(1)) for p in pats for m in p.finditer(log)]
        if hits:
            value = float(max(hits)[1].replace(",", ""))
            out[key] = int(value) if key == "kv_cache_tokens" else value
    return out


def per_chat_mib(parsed: dict) -> float | None:
    """Cache memory one full-length chat takes, as vLLM sizes it."""
    gib, conc = parsed.get("kv_cache_gib"), parsed.get("max_concurrency")
    return gib * 1024 / conc if gib and conc else None


_BACKEND_ROW = re.compile(r"\]\s+attention\s+\|\s+(\d+)\s+\|\s+(\S+)")


def attention_backends(log: str) -> str:
    """vLLM's "Backends selected" table, attention rows only: 'TRITON_ATTN x35'."""
    rows = [f"{b} x{n}" for n, b in _BACKEND_ROW.findall(log)]
    return ", ".join(dict.fromkeys(rows))


def flashinfer_disabled(log: str) -> bool:
    return "FlashInfer kernels are disabled" in log


_POOL = re.compile(rf"CUDA graph pool memory: {_N} GiB \(actual\), {_N} GiB \(estimated\)")
_INIT = re.compile(rf"init engine \(profile, create kv cache, warmup model\) took {_N} s"
                   rf"(?: \(compilation: {_N} s\))?")
_CAPTURE = re.compile(r"'cudagraph_capture_sizes': \[([\d, ]*)\]")
_MODE = re.compile(r"'cudagraph_mode': <CUDAGraphMode\.(\w+)")
_GRAPH_SECS = re.compile(r"Graph capturing finished in ([\d.]+) secs")


def graph_settings(log: str) -> dict:
    """CUDA graph and startup-time facts; the last line of each kind wins (graph
    capture is logged twice when vLLM measures, then captures for real)."""
    out: dict = {}
    if pools := _POOL.findall(log):
        out["graph_pool_actual_gib"], out["graph_pool_est_gib"] = map(float, pools[-1])
    if sizes := _CAPTURE.findall(log):
        nums = [int(x) for x in sizes[-1].split(",") if x.strip()]
        out["capture_sizes_n"], out["capture_size_max"] = len(nums), max(nums, default=0)
    if modes := _MODE.findall(log):
        out["cudagraph_mode"] = modes[-1]
    if secs := _GRAPH_SECS.findall(log):
        out["graph_capture_secs"] = sum(float(s) for s in secs)
    if inits := _INIT.findall(log):
        total, comp = inits[-1]
        out["init_engine_secs"] = float(total)
        out["compile_secs"] = float(comp) if comp else None
    return out
