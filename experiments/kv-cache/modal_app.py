"""Modal app for the KV cache study: five images, two Volumes, seven functions.

  download(model)        CPU: pinned weights into the kv-cache-weights Volume
  fetch_longbench()      CPU: LongBench data.zip into the kv-cache-data Volume (once)
  prepare_prompts(model) CPU: prompts trimmed with that model's tokenizer
  run(spec)              A10: start vLLM, read its startup log, run benchmark points
  run_flashinfer(spec)   same, on a CUDA devel image with FlashInfer (prebuilt + JIT)
  run_ple(spec)          same, on an image with the Gemma 4 per-layer embedding
                         offload patch (vLLM PR 62354, not merged)
  run_fi_ple(spec)       same, FlashInfer image plus that patch

A spec picks its function with spec["image"] ("base", "flashinfer", "ple", "fi-ple"),
and may name another checkpoint of its model with spec["checkpoint"] = {repo, revision}.

The numbered scripts call these and save what comes back under results/.
Run them from this folder: `modal run 02_capacity.py ...`.
"""
from __future__ import annotations

import csv
import datetime as dt
import functools
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

VLLM_VERSION = "0.36.0"
GPU = "A10"
MAX_MODEL_LEN = 8192
OUTPUT_TOKENS = 256
BUDGETS = {"long": MAX_MODEL_LEN - OUTPUT_TOKENS, "short": 1024 - OUTPUT_TOKENS}  # 7,936 / 768
MAX_NUM_SEQS = 512
GPU_MEMORY_UTILIZATION = 0.9  # profiled mode; 0.9 of an A10's 22.3 GiB is about the post's 20 GiB
TEMPLATE_KWARGS = {"enable_thinking": False}
LONGBENCH = ("zai-org/LongBench", "5e628be450b7e67fb7ae6e201bd6d8f7056f7672")
LONGBENCH_ZIP = "/data/longbench/data.zip"
IGNORE = ["consolidated*", "original/*", "*.pth", "*.gguf", "*.bin", "*.onnx"]
URL = "http://127.0.0.1:8000"

app = modal.App("kv-cache-study")
weights_vol = modal.Volume.from_name("kv-cache-weights", create_if_missing=True)
data_vol = modal.Volume.from_name("kv-cache-data", create_if_missing=True)

PLE_PATCH = HERE / "patches" / "gemma4-ple-offload-pr62354.patch"
_APPLY_PLE = ("python -c \"import importlib.util as u, os, subprocess; "
              "d = os.path.dirname(u.find_spec('vllm').submodule_search_locations[0]); "
              "subprocess.run(['patch', '-p1', '-i', '/root/ple.patch', '-d', d], check=True)\"")

_vllm = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"vllm[bench]=={VLLM_VERSION}", "nvidia-ml-py", "pyyaml")
    .env({"HF_HOME": "/weights/hf", "HF_XET_CACHE": "/tmp/xet", "HF_XET_HIGH_PERFORMANCE": "1"})
)


def _with_code(img: modal.Image) -> modal.Image:
    return (img.add_local_python_source("prompts", "sampler", "vllm_log")
            .add_local_file(HERE / "models.yaml", "/root/models.yaml"))


image = _with_code(_vllm)
# FlashInfer JIT-compiles kernels its prebuilt sm86 set lacks (Gemma 4's head dims 256/512),
# so this image needs nvcc: a CUDA devel base matching torch 2.14.0's CUDA (13.0).
_flashinfer = (
    modal.Image.from_registry("nvidia/cuda:13.0.3-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(f"vllm[bench]=={VLLM_VERSION}", "nvidia-ml-py", "pyyaml", "ninja")
    .env({"HF_HOME": "/weights/hf", "HF_XET_CACHE": "/tmp/xet", "HF_XET_HIGH_PERFORMANCE": "1",
          "CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": "8.6"})
    .run_commands("nvcc --version",
                  "python -c 'import torch; print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda)'",
                  "FLASHINFER_DISABLE_VERSION_CHECK=1 python -m flashinfer download-kernels --sm sm86")
)
image_flashinfer = _with_code(_flashinfer)
image_ple = _with_code(
    _vllm.apt_install("patch")
    .add_local_file(PLE_PATCH, "/root/ple.patch", copy=True)
    .run_commands(_APPLY_PLE)
)
image_fi_ple = _with_code(  # FlashInfer image plus the PR 62354 patch
    _flashinfer.apt_install("patch")
    .add_local_file(PLE_PATCH, "/root/ple.patch", copy=True)
    .run_commands(_APPLY_PLE)
)


# ---------- helpers (local and in containers) ----------

@functools.cache
def models() -> tuple[dict, ...]:
    import yaml
    path = HERE / "models.yaml" if (HERE / "models.yaml").exists() else Path("/root/models.yaml")
    return tuple(yaml.safe_load(path.read_text())["models"])


def get_model(name: str) -> dict:
    by_name = {m["name"]: m for m in models()}
    if name not in by_name:
        raise KeyError(f"{name!r} is not in models.yaml")
    return by_name[name]


def select(which: str) -> list[dict]:
    """'all', 'picked', or a comma list of names."""
    if which == "all":
        return list(models())
    if which == "picked":
        return [m for m in models() if m["picked"]]
    return [get_model(n.strip()) for n in which.split(",")]


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def run_id(test: str, name: str, mode: str = "") -> str:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
    return "-".join(x for x in (stamp, test, slug(name), mode) if x)


def _sort_key(v: str):
    try:
        return (0, float(v), "")
    except (TypeError, ValueError):
        return (1, 0.0, str(v))


def upsert_csv(path: Path, rows: list[dict], key: tuple[str, ...]) -> None:
    """Replace rows with the same key, keep the rest, sort by key (numbers as numbers).
    Holds a lock file so two local runs writing the same table cannot drop rows."""
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _upsert(path, rows, key)


def _upsert(path: Path, rows: list[dict], key: tuple[str, ...]) -> None:
    old = list(csv.DictReader(path.open())) if path.exists() else []
    new_keys = {tuple(str(r.get(k, "")) for k in key) for r in rows}
    allrows = [r for r in old if tuple(r.get(k, "") for k in key) not in new_keys] + rows
    fields: list[str] = []
    for r in allrows:
        fields += [k for k in r if k not in fields]
    allrows.sort(key=lambda r: tuple(_sort_key(r.get(k, "")) for k in key))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(allrows)
    tmp.replace(path)


def capacity_for(name: str) -> dict | None:
    """The capacity row fill and decode should use: pinned if vLLM started that
    way, else profiled; None if neither started. From results/capacity.csv."""
    path = HERE / "results" / "capacity.csv"
    if not path.exists():
        return None
    rows = {r["mode"]: r for r in csv.DictReader(path.open())
            if r["model"] == name and r["status"] == "ready" and r.get("max_concurrency_8k")}
    for mode in ("pinned", "profiled"):
        if mode in rows:
            r = rows[mode]
            return {"mode": mode, "max_concurrency": int(float(r["max_concurrency_8k"])),
                    "kv_cache_tokens": int(float(r["kv_cache_tokens"]))}
    return None


def resolve_points(points: list[dict], startup: dict) -> list[dict]:
    """Fill in points marked at_max from this server's own startup log: long prompts
    use its max concurrency at 8K, short its cache tokens / 1,024. A fill point
    (no concurrency) sends that many; a decode point runs that many, capped at
    max-num-seqs, and drops levels above it unless marked fixed. Repeats are dropped."""
    most = {"long": startup.get("max_concurrency"),
            "short": startup.get("kv_cache_tokens", 0) / 1024 or None}
    out, seen = [], set()
    for p in points:
        n = most[p["prompts"]]
        if p.get("fixed") or (not p.get("at_max") and (p.get("concurrency") is None or n is None)):
            q = p
        elif n is None:
            continue
        elif p.get("concurrency") is None:
            q = {**p, "name": f"fill-{int(n)}", "num_prompts": int(n)}
        else:
            cmax = max(1, min(MAX_NUM_SEQS, int(n)))
            c = cmax if p.get("at_max") else p["concurrency"]
            if c > cmax:
                continue
            q = {**p, "name": f"{p['prompts']}-c{c}", "num_prompts": max(3 * c, 16),
                 "concurrency": c}
        q = {k: v for k, v in q.items() if k not in ("at_max", "fixed")}
        key = (q["prompts"], q["num_prompts"], q["concurrency"])
        if key not in seen:
            seen.add(key)
            out.append(q)
    return out


def startup_cols(spec: dict, res: dict) -> dict:
    """What this run's own server reported at startup, for the result rows."""
    st = res["startup"]
    return {"max_num_batched_tokens": spec.get("batched_tokens") or "",
            "vllm_weights_gib": st.get("weights_gib"),
            "vllm_kv_cache_gib": st.get("kv_cache_gib"),
            "vllm_kv_cache_tokens": st.get("kv_cache_tokens"),
            "vllm_max_concurrency_8k": st.get("max_concurrency")}


def collect(specs: list[dict], table: str, key: tuple[str, ...], to_rows) -> None:
    """Run specs on the GPU in parallel (each on the function its spec["image"]
    names); in spec order, save each one's files under results/runs/<run_id>/ and
    upsert its rows into results/<table>.csv. A failed run still gets a row, with
    the error as its status. Modal queues containers past the plan's GPU limit."""
    calls = [RUNNERS[spec.get("image", "base")].spawn(spec) for spec in specs]
    for call, spec in zip(calls, specs):
        try:
            res = call.get()
        except Exception as e:  # noqa: BLE001 - recorded in the row
            res = e
        if isinstance(res, BaseException):
            rows = [{"model": spec["model"], "mode": spec["mode"], "run_id": spec["run_id"],
                     "status": f"error: {type(res).__name__}: {res}"[:300]}]
        else:
            base = HERE / "results" / "runs" / res["run_id"]
            for rel, text in res["files"].items():
                (base / rel).parent.mkdir(parents=True, exist_ok=True)
                (base / rel).write_text(text)
            rows = to_rows(spec, res)
        for r in rows:
            print(r)
        upsert_csv(HERE / "results" / f"{table}.csv", rows, key)


# ---------- CPU functions ----------

@app.function(image=image, cpu=4, memory=8192, timeout=3600, volumes={"/weights": weights_vol})
def download(name: str, repo: str = "", revision: str = "") -> dict:
    """The model's pinned weights, or another checkpoint of it (repo + revision)."""
    from huggingface_hub import snapshot_download
    m = {**get_model(name), **({"repo": repo, "revision": revision} if repo else {})}
    t0 = time.time()
    path = snapshot_download(m["repo"], revision=m["revision"], ignore_patterns=IGNORE)
    weights_vol.commit()
    size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    return {"model": name, "gb": round(size / 1e9, 2), "seconds": round(time.time() - t0)}


@app.function(image=image, timeout=1800, volumes={"/data": data_vol})
def fetch_longbench() -> str:
    from huggingface_hub import hf_hub_download
    if not Path(LONGBENCH_ZIP).exists():
        src = hf_hub_download(LONGBENCH[0], "data.zip", repo_type="dataset",
                              revision=LONGBENCH[1], cache_dir="/tmp/hf")
        Path(LONGBENCH_ZIP).parent.mkdir(parents=True, exist_ok=True)
        tmp = LONGBENCH_ZIP + ".tmp"
        with open(src, "rb") as a, open(tmp, "wb") as b:
            b.write(a.read())
        os.replace(tmp, LONGBENCH_ZIP)
        data_vol.commit()
    return LONGBENCH_ZIP


@app.function(image=image, cpu=8, memory=16384, timeout=3600,
              volumes={"/weights": weights_vol, "/data": data_vol})
def prepare_prompts(name: str) -> dict:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    import prompts

    weights_vol.reload()
    data_vol.reload()
    m = get_model(name)
    pool = prompts.load_pool(LONGBENCH_ZIP)
    snap = snapshot_download(m["repo"], revision=m["revision"], ignore_patterns=IGNORE, local_files_only=True)
    count, render = prompts.make_counter(AutoTokenizer.from_pretrained(snap), TEMPLATE_KWARGS)

    out_dir = Path("/data/prompts") / slug(name)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {"model": name, "pool": len(pool), "longbench_revision": LONGBENCH[1],
             "template_kwargs": TEMPLATE_KWARGS}
    for label, budget in BUDGETS.items():
        kept = [r for r in (prompts.fit(i, count, budget) for i in pool) if r]
        tmp = out_dir / f"{label}.jsonl.tmp"
        with tmp.open("w") as f:
            for r in kept:
                f.write(json.dumps({"prompt": render(r["prompt"]), "id": r["id"],
                                    "prompt_tokens": r["prompt_tokens"]}) + "\n")
        tmp.replace(out_dir / f"{label}.jsonl")
        lens = [r["prompt_tokens"] for r in kept]
        stats[label] = {"budget": budget, "kept": len(kept),
                        "min_tokens": min(lens, default=None),
                        "max_tokens": max(lens, default=None),
                        "ids": [r["id"] for r in kept]}
    data_vol.commit()
    return stats


# ---------- GPU function ----------

def serve_cmd(m: dict, snap: str, mode: str, batched_tokens: int | None = None,
              extra_args: list[str] | None = None) -> list[str]:
    """pinned: cache budget = the post's cache_left_gib.
    profiled: vLLM measures what is left at 0.9 GPU memory use.
    batched_tokens: prompt tokens read per step (vLLM's default is 2,048).
    extra_args: more vllm serve flags (06_gemma_arms.py)."""
    cmd = ["vllm", "serve", snap, "--served-model-name", m["repo"],
           "--host", "127.0.0.1", "--port", "8000",
           "--max-model-len", str(MAX_MODEL_LEN), "--max-num-seqs", str(MAX_NUM_SEQS),
           "--no-enable-prefix-caching", "--no-enable-extensible-kv-cache",
           "--kv-cache-dtype", "auto", *m.get("vllm_args", [])]
    if batched_tokens:
        cmd += ["--max-num-batched-tokens", str(batched_tokens)]
    cmd += list(extra_args or [])
    if mode == "pinned":
        return cmd + ["--kv-cache-memory-bytes", str(int(m["post"]["cache_left_gib"] * 2**30))]
    if mode == "profiled":
        return cmd + ["--gpu-memory-utilization", str(GPU_MEMORY_UTILIZATION)]
    raise ValueError(mode)


def _wait_ready(proc: subprocess.Popen, timeout: float = 1200) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"{URL}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except OSError:
            pass
        time.sleep(2)
    return False


GPU_KW = dict(gpu=GPU, cpu=8, memory=32768, timeout=3 * 3600,
              volumes={"/weights": weights_vol, "/data": data_vol})


@app.function(image=image, **GPU_KW)
def run(spec: dict) -> dict:
    return _run(spec)


@app.function(image=image_flashinfer, **GPU_KW)
def run_flashinfer(spec: dict) -> dict:
    return _run(spec)


@app.function(image=image_ple, **GPU_KW)
def run_ple(spec: dict) -> dict:
    return _run(spec)


@app.function(image=image_fi_ple, **GPU_KW)
def run_fi_ple(spec: dict) -> dict:
    return _run(spec)


RUNNERS = {"base": run, "flashinfer": run_flashinfer, "ple": run_ple, "fi-ple": run_fi_ple}


def _run(spec: dict) -> dict:
    """spec: {run_id, model, mode, image?, checkpoint?, env?, batched_tokens?, extra_args?, points: [{name,
    prompts, num_prompts, concurrency, at_max?, fixed?, keep_texts?}]}; at_max points
    are sized from this server's startup log. `prompts` is 'long' or 'short';
    concurrency None sends everything at once. keep_texts returns the generated texts.
    Full files stay on the data Volume under runs/<run_id>/; smaller copies come back."""
    from huggingface_hub import snapshot_download
    import vllm_log

    weights_vol.reload()
    data_vol.reload()
    os.environ["HF_HUB_OFFLINE"] = "1"
    m = {**get_model(spec["model"]), **(spec.get("checkpoint") or {})}  # same prompts, other weights
    out = Path("/data/runs") / spec["run_id"]
    out.mkdir(parents=True, exist_ok=True)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    snap = snapshot_download(m["repo"], revision=m["revision"], ignore_patterns=IGNORE, local_files_only=True)
    cmd = serve_cmd(m, snap, spec["mode"], spec.get("batched_tokens"), spec.get("extra_args"))
    args = {**spec, "repo": m["repo"], "revision": m["revision"], "vllm_version": VLLM_VERSION,
            "gpu": smi, "serve_cmd": cmd,
            "started_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    files: dict[str, str] = {}
    points: list[dict] = []
    log_path = out / "vllm.log"
    with log_path.open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, **(spec.get("env") or {})})
        try:
            ready = _wait_ready(proc)
            todo = resolve_points(spec["points"], vllm_log.parse(log_path.read_text())) if ready else []
            args["points_run"] = todo
            for p in todo:
                points.append(_bench_point(m, snap, p, out, files))
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
    files["vllm.log"] = log_path.read_text()
    parsed = vllm_log.parse(files["vllm.log"])
    args["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    files["args.json"] = json.dumps(args, indent=1)
    (out / "args.json").write_text(files["args.json"])
    data_vol.commit()
    return {"run_id": spec["run_id"], "status": "ready" if ready else "failed", "gpu": smi,
            "startup": {**parsed, "mib_per_chat": vllm_log.per_chat_mib(parsed),
                        "attention_backends": vllm_log.attention_backends(files["vllm.log"]),
                        "flashinfer_disabled": vllm_log.flashinfer_disabled(files["vllm.log"]),
                        **vllm_log.graph_settings(files["vllm.log"])},
            "points": points, "files": files}


BENCH_KEYS = ("completed", "failed", "duration", "output_throughput",
              "median_ttft_ms", "p99_ttft_ms", "median_tpot_ms", "p99_tpot_ms",
              "median_itl_ms", "p99_itl_ms")


def _bench_point(m: dict, snap: str, p: dict, out: Path, files: dict) -> dict:
    import sampler

    pdir = out / p["name"]
    pdir.mkdir(parents=True, exist_ok=True)
    dataset = Path("/data/prompts") / slug(m["name"]) / f"{p['prompts']}.jsonl"
    unique = sum(1 for _ in dataset.open())
    cmd = ["vllm", "bench", "serve", "--backend", "openai", "--base-url", URL,
           "--model", m["repo"], "--tokenizer", snap,
           *(["--tokenizer-mode", "hf"] if "--tokenizer-mode" in m.get("vllm_args", []) else []),
           "--dataset-name", "custom", "--dataset-path", str(dataset), "--skip-chat-template",
           "--custom-output-len", str(OUTPUT_TOKENS), "--ignore-eos",
           "--num-prompts", str(p["num_prompts"]), "--request-rate", "inf",
           "--temperature", "0", "--seed", "0",
           "--percentile-metrics", "ttft,tpot,itl", "--metric-percentiles", "50,99",
           "--save-result", "--save-detailed", "--result-dir", str(pdir),
           "--result-filename", "bench.json", "--disable-tqdm"]
    if p.get("concurrency"):
        cmd += ["--max-concurrency", str(p["concurrency"])]
    vcsv, gcsv = pdir / "vllm_metrics.csv", pdir / "gpu.csv"
    before = sampler.snapshot(f"{URL}/metrics")
    with sampler.Sampler(f"{URL}/metrics", str(vcsv), str(gcsv)) as s:
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=5400)
            rc, stdout, stderr = res.returncode, res.stdout, res.stderr
        except subprocess.TimeoutExpired as e:
            rc, stdout, stderr = "timeout", str(e.stdout or ""), str(e.stderr or "")
        time.sleep(2)
    after = sampler.snapshot(f"{URL}/metrics")

    rel = p["name"]
    files[f"{rel}/bench_stdout.txt"] = stdout[-20000:] + "\n--- stderr ---\n" + stderr[-20000:]
    for f in (vcsv, gcsv):
        if f.exists():
            files[f"{rel}/{f.name}"] = f.read_text()
    bench = json.loads((pdir / "bench.json").read_text()) if (pdir / "bench.json").exists() else {}
    if bench:  # the copy that comes back drops per-token lists and texts
        drop = ("itls", "errors") if p.get("keep_texts") else ("itls", "generated_texts", "errors")
        slim = {k: v for k, v in bench.items() if k not in drop}
        files[f"{rel}/bench.json"] = json.dumps(slim, indent=1)
    out_lens = bench.get("output_lens") or []
    delta = lambda k: (after[k] - before[k]) if after.get(k) is not None and before.get(k) is not None else None
    preempt = delta("preemptions_total")
    return {"name": rel, **p, "returncode": rc, "bench_cmd": " ".join(cmd),
            "unique_prompts": unique, "repeats_prompts": p["num_prompts"] > unique,
            "all_outputs_full": bool(out_lens) and all(n == OUTPUT_TOKENS for n in out_lens),
            "sampled_peak_running": s.peak.get("running"),
            "sampled_peak_waiting": s.peak.get("waiting"),
            "sampled_peak_kv_cache_usage": s.peak.get("kv_cache_usage"),
            "preemptions": preempt,
            # Chats wait in line while earlier prompts are read (2,048 tokens a step), so
            # waiting alone is normal. Over capacity = paused, or never all running at once.
            "over_capacity": bool(preempt) or (s.peak.get("running") or 0) < min(
                p["num_prompts"], p.get("concurrency") or p["num_prompts"]),
            "sampler_errors": "; ".join(s.errors),
            **{k: bench.get(k) for k in BENCH_KEYS}}
