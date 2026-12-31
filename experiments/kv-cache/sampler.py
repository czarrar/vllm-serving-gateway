"""Record vLLM's /metrics and the GPU (NVML) to CSV while a benchmark runs.

Peaks are the highest sampled values (one reading a second), so they can
miss a short spike. Counters (preemptions, tokens) come from `snapshot()`
taken right before and after the benchmark, so those deltas are exact.
"""
from __future__ import annotations

import csv
import threading
import time
import urllib.request

VLLM_FIELDS = {
    "vllm:kv_cache_usage_perc": "kv_cache_usage",
    "vllm:num_requests_running": "running",
    "vllm:num_requests_waiting": "waiting",
    "vllm:num_preemptions_total": "preemptions_total",
    "vllm:generation_tokens_total": "generation_tokens_total",
}
GPU_FIELDS = ["t", "mem_used_gib", "gpu_busy_pct", "mem_busy_pct", "power_w"]


def parse_metrics(text: str) -> dict:
    """Sum each wanted metric across its label sets; None if absent."""
    out: dict = {k: None for k in VLLM_FIELDS.values()}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name in VLLM_FIELDS:
            try:
                value = float(line.rsplit(" ", 1)[1])
            except ValueError:
                continue
            key = VLLM_FIELDS[name]
            out[key] = (out[key] or 0.0) + value
    return out


def snapshot(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as r:
        return parse_metrics(r.read().decode())


class Sampler:
    """Background thread: NVML every `every` s, /metrics every second."""

    def __init__(self, url: str, vllm_csv: str, gpu_csv: str, every: float = 0.5):
        self.url, self.vllm_csv, self.gpu_csv, self.every = url, vllm_csv, gpu_csv, every
        self.peak: dict = {}
        self.errors: list[str] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=10)

    def _error(self, where: str, e: Exception):
        if len(self.errors) < 20:
            self.errors.append(f"{where}: {type(e).__name__}: {e}")

    def _run(self):
        with open(self.vllm_csv, "w", newline="") as fv, open(self.gpu_csv, "w", newline="") as fg:
            wv = csv.DictWriter(fv, fieldnames=["t", *VLLM_FIELDS.values()])
            wg = csv.DictWriter(fg, fieldnames=GPU_FIELDS)
            wv.writeheader()
            wg.writeheader()
            nvml = self._nvml()
            t0, next_vllm = time.monotonic(), 0.0
            while not self._stop.is_set():
                t = round(time.monotonic() - t0, 3)
                if nvml:
                    try:
                        wg.writerow({"t": t, **nvml()})
                    except Exception as e:
                        self._error("nvml", e)
                if t >= next_vllm:
                    next_vllm = t + 1.0
                    try:
                        row = snapshot(self.url)
                        wv.writerow({"t": t, **row})
                        for k in ("kv_cache_usage", "running", "waiting"):
                            if row[k] is not None:
                                self.peak[k] = max(self.peak.get(k, 0.0), row[k])
                    except Exception as e:
                        self._error("metrics", e)
                fv.flush()
                fg.flush()
                self._stop.wait(self.every)

    def _nvml(self):
        try:
            import pynvml
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception as e:
            self._error("nvml init", e)
            return None

        def read():
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            util = pynvml.nvmlDeviceGetUtilizationRates(h)
            return {"mem_used_gib": round(mem.used / 2**30, 3), "gpu_busy_pct": util.gpu,
                    "mem_busy_pct": util.memory,
                    "power_w": round(pynvml.nvmlDeviceGetPowerUsage(h) / 1000, 1)}
        return read
