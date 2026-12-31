"""Step 6: Gemma 4 E2B serving options, each on its own server, all with
8,192-token prompt chunks (--max-num-batched-tokens 8192) unless --batched-tokens says otherwise.

    modal run 06_gemma_arms.py                                   # base, fast-prefill, flashinfer, both
    modal run 06_gemma_arms.py --arms base,ple-offload
    modal run 06_gemma_arms.py --arms fi-fp-cap64,fi-fp-cap128 --suite screen
    modal run 06_gemma_arms.py --arms fast-prefill --replicate 1

Each arm in ARMS names one configuration: the image (which function runs it), the
extra vllm serve flags and, optionally, a different checkpoint of the same model
(same tokenizer and prompts). Give a new configuration a new arm name.

Suites (points each server runs, in order):
  full    8 long prompts at 8 at once with texts kept (compared with base), the fill
          test (216 long prompts at once), then long prompts at fixed 16, 64, 160
  screen  the check, then long prompts at 16 and 64
  quant   the check, short prompts at 1 and 16 (decode-heavy), long prompts at 64

Rows go to results/gemma_arms.csv keyed by (arm, config, replicate, point): config is a
short hash of checkpoint, revision, image, flags and chunk size, so a changed arm or a
replicate never overwrites another configuration's rows.
"""
import hashlib
import json

from modal_app import app, capacity_for, collect, get_model, run_id, startup_cols

MODEL = "Gemma 4 E2B"
FI = ["--attention-backend", "FLASHINFER"]
TRITON = ["--attention-backend", "TRITON_ATTN"]
FAST = ["--kv-sharing-fast-prefill"]
PLE = ["--cpu-offload-gb", "5", "--cpu-offload-params", "embed_tokens_per_layer"]
CAP = lambda n: ["--max-cudagraph-capture-size", str(n)]  # noqa: E731
CC = lambda d: ["--compilation-config", json.dumps(d, separators=(",", ":"))]  # noqa: E731
W4A16 = {"repo": "google/gemma-4-E2B-it-qat-w4a16-ct",
         "revision": "971342c08f607aa7779983f6b5289778b5d271a7"}
MOBILE = {"repo": "google/gemma-4-E2B-it-qat-mobile-ct",
          "revision": "594b1c7919e98f8275aefdc844c306d709e61727"}


def arm(image: str, args: list[str], checkpoint: dict | None = None,
        env: dict | None = None) -> dict:
    """env: extra environment variables for vllm serve (part of the config hash when set)."""
    return {"image": image, "args": args, "checkpoint": checkpoint, "env": env or {}}


ARMS = {
    "base": arm("base", []),
    "fast-prefill": arm("base", FAST),
    "flashinfer": arm("flashinfer", FI),
    "flashinfer+fast-prefill": arm("flashinfer", FI + FAST),
    "ple-offload": arm("ple", PLE),
    "ple-offload+fast-prefill": arm("ple", PLE + FAST),
    # CUDA graph sizing, all on the FlashInfer (CUDA devel) image
    "triton-fp@fi-image": arm("flashinfer", TRITON + FAST),
    "fi-fp-cap64": arm("flashinfer", FI + FAST + CAP(64)),
    "fi-fp-cap128": arm("flashinfer", FI + FAST + CAP(128)),
    "fi-fp-cap256": arm("flashinfer", FI + FAST + CAP(256)),
    "fi-fp-sparse128": arm("flashinfer", FI + FAST + CC(
        {"cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 48, 64, 96, 128]})),
    "fi-fp-decode-only": arm("flashinfer", FI + FAST + CC({"cudagraph_mode": "FULL_DECODE_ONLY"})),
    "fi-fp-decode-only-cap64": arm("flashinfer", FI + FAST + CAP(64) + CC(
        {"cudagraph_mode": "FULL_DECODE_ONLY"})),
    "fi-fp-cap64+ple": arm("fi-ple", FI + FAST + CAP(64) + PLE),
    "fi-fp-sparse128+ple": arm("fi-ple", FI + FAST + PLE + CC(
        {"cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 48, 64, 96, 128]})),
    # same-image Triton control with FlashInfer's sampler off (base image falls back to PyTorch)
    "triton-fp@fi-image-nofisampler": arm("flashinfer", TRITON + FAST,
                                          env={"VLLM_USE_FLASHINFER_SAMPLER": "0"}),
    "fi-fp-cap64-nofisampler": arm("flashinfer", FI + FAST + CAP(64),
                                   env={"VLLM_USE_FLASHINFER_SAMPLER": "0"}),
    "fi-fp-cap64-nofisampler+ple": arm("fi-ple", FI + FAST + CAP(64) + PLE,
                                       env={"VLLM_USE_FLASHINFER_SAMPLER": "0"}),
    "w4a16+ple+fast-prefill": arm("ple", PLE + FAST, W4A16),
    "mobile+fi-cap64-nofis": arm("flashinfer", FI + FAST + CAP(64), MOBILE,
                                 env={"VLLM_USE_FLASHINFER_SAMPLER": "0"}),
    # Google's quantized checkpoints (same model, own quantization config)
    "w4a16+fast-prefill": arm("base", FAST, W4A16),
    "mobile+fast-prefill": arm("base", FAST, MOBILE),
}
FIELDS = ("returncode", "num_prompts", "completed", "failed", "all_outputs_full",
          "sampled_peak_running", "sampled_peak_waiting", "sampled_peak_kv_cache_usage",
          "preemptions", "over_capacity", "duration", "output_throughput",
          "median_ttft_ms", "p99_ttft_ms", "median_tpot_ms", "p99_tpot_ms",
          "median_itl_ms", "p99_itl_ms", "sampler_errors")
KEY = ("arm", "config", "replicate", "point")
GRAPH = ("graph_pool_actual_gib", "graph_pool_est_gib", "capture_sizes_n", "capture_size_max",
         "cudagraph_mode", "graph_capture_secs", "init_engine_secs", "compile_secs")


def checkpoint(a: dict) -> dict:
    m = get_model(MODEL)
    return a["checkpoint"] or {"repo": m["repo"], "revision": m["revision"]}


def config_id(a: dict, batched_tokens: int) -> str:
    ck = checkpoint(a)
    parts = [ck["repo"], ck["revision"], a["image"], a["args"], batched_tokens]
    blob = json.dumps(parts + ([sorted(a["env"].items())] if a.get("env") else []))
    return hashlib.sha1(blob.encode()).hexdigest()[:8]


def _check() -> dict:
    return {"name": "check-c8", "prompts": "long", "num_prompts": 8, "concurrency": 8,
            "fixed": True, "keep_texts": True}


def _level(prompts: str, c: int) -> dict:
    return {"name": f"{prompts}-c{c}", "prompts": prompts, "num_prompts": max(3 * c, 16),
            "concurrency": c, "fixed": True}


def points(fill: int, levels: list[int], suite: str = "full") -> list[dict]:
    if suite == "screen":
        return [_check()] + [_level("long", c) for c in (16, 64)]
    if suite == "quant":
        return [_check(), _level("short", 1), _level("short", 16), _level("long", 64)]
    if suite != "full":
        raise ValueError(suite)
    return ([_check(), {"name": f"fill-{fill}", "prompts": "long", "num_prompts": fill,
                        "concurrency": None}]
            + [_level("long", c) for c in levels])


def to_rows(spec, res):
    st = res["startup"]
    base = {"arm": spec["arm"], "config": spec["config"], "replicate": spec["replicate"],
            "checkpoint": spec["checkpoint"]["repo"], "revision": spec["checkpoint"]["revision"],
            "image": spec["image"], "gpu": res.get("gpu", ""), "model": spec["model"], "mode": spec["mode"],
            "status": res["status"], "extra_args": " ".join(spec["extra_args"]),
            "env": " ".join(f"{k}={v}" for k, v in sorted(spec.get("env", {}).items())),
            **startup_cols(spec, res), "attention_backends": st.get("attention_backends"),
            "flashinfer_disabled": st.get("flashinfer_disabled"), **{k: st.get(k) for k in GRAPH}}
    return [{**base, "point": p["name"], "concurrency": p["concurrency"],
             **{k: p.get(k) for k in FIELDS}, "run_id": spec["run_id"]}
            for p in res["points"]] or [{**base, "point": "", "run_id": spec["run_id"]}]


@app.local_entrypoint()
def main(arms: str = "base,fast-prefill,flashinfer,flashinfer+fast-prefill",
         levels: str = "16,64,160", fill: int = 0, batched_tokens: int = 8192,
         suite: str = "full", replicate: int = 0):
    m = get_model(MODEL)
    cap = capacity_for(MODEL)
    pts = points(fill or m["post"]["chats_8k"], [int(c) for c in levels.split(",")], suite)
    specs = []
    for name in arms.split(","):
        a = ARMS[name]
        tag = f"{cap['mode']}-b{batched_tokens}-{name.replace('+', '-').replace('@', '-')}"
        specs.append({"run_id": run_id("arms", MODEL, tag + (f"-r{replicate}" if replicate else "")),
                      "model": MODEL, "mode": cap["mode"], "arm": name, "image": a["image"],
                      "checkpoint": checkpoint(a), "config": config_id(a, batched_tokens),
                      "replicate": replicate, "batched_tokens": batched_tokens,
                      "extra_args": a["args"], "env": a["env"], "points": pts})
    collect(specs, "gemma_arms", KEY, to_rows)
