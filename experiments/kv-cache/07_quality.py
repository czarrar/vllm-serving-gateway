"""Step 7: answer quality of Gemma 4 E2B checkpoints on the LongBench prompts.

    modal run 07_quality.py                                     # BF16, w4a16, mobile
    modal run 07_quality.py --arms fast-prefill,mobile+fi-cap64-nofis --sets long

Each arm (a name from 06_gemma_arms.ARMS, so the server flags, image and checkpoint are
the benchmarked ones) starts its own server and answers every prompt of each set
(prompts/gemma-4-e2b/{long,short}.jsonl: hotpotqa, 2wikimqa, musique trimmed to 7,936
or 768 tokens): greedy, up to 32 new tokens (LongBench's length for these tasks),
stopping at the model's end of turn. Answers are scored as LongBench does: first line
of the answer, qa_f1_score against each reference, best reference kept.

Rows go to results/quality.csv keyed by (arm, config, set, task); answers and logs
to results/runs/<run_id>/. results/quality_summary.md compares every arm with --ref
on the same prompts (paired bootstrap of the F1 difference).
"""
from __future__ import annotations

import csv
import datetime as dt
import importlib
import json
import os
import random
import re
import string
import subprocess
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from modal_app import (HERE, IGNORE, LONGBENCH_ZIP, URL, VLLM_VERSION, _wait_ready, app,
                       data_vol, get_model, image, image_flashinfer, image_ple, run_id,
                       serve_cmd, slug, upsert_csv, weights_vol)

MODEL = "Gemma 4 E2B"
MAX_NEW_TOKENS = 32
CONCURRENCY = 64
KEY = ("arm", "config", "set", "task")
DEFAULT_ARMS = "fast-prefill,w4a16+fast-prefill,mobile+fast-prefill"


# ---------- LongBench scoring (metrics.py and eval.py of THUDM/LongBench) ----------

def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_score(prediction: list[str], ground_truth: list[str]) -> float:
    num_same = sum((Counter(prediction) & Counter(ground_truth)).values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(prediction)
    recall = num_same / len(ground_truth)
    return 2 * precision * recall / (precision + recall)


def qa_f1_score(prediction: str, ground_truth: str) -> float:
    return f1_score(normalize_answer(prediction).split(), normalize_answer(ground_truth).split())


def score(prediction: str, answers: list[str]) -> float:
    """eval.py: the three QA sets keep the first line of the answer; best reference wins."""
    first = prediction.lstrip("\n").split("\n")[0]
    return max((qa_f1_score(first, a) for a in answers), default=0.0)


def paired_bootstrap(deltas: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval of the mean of per-prompt differences."""
    rng = random.Random(seed)
    k = len(deltas)
    means = sorted(sum(deltas[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def load_answers(zip_path: str, ids: set[str]) -> dict[str, list[str]]:
    out = {}
    with zipfile.ZipFile(zip_path) as z:
        for task in sorted({i.split("/")[0] for i in ids}):
            with z.open(f"data/{task}.jsonl") as f:
                for line in f:
                    row = json.loads(line)
                    key = f"{task}/{row['_id']}"
                    if key in ids:
                        out[key] = row["answers"]
    return out


# ---------- GPU function ----------

def _ask(served: str, prompt: str) -> dict:
    import urllib.request
    body = json.dumps({"model": served, "prompt": prompt, "max_tokens": MAX_NEW_TOKENS,
                       "temperature": 0, "seed": 0}).encode()
    req = urllib.request.Request(f"{URL}/v1/completions", body,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        res = json.loads(r.read())
    c = res["choices"][0]
    return {"text": c["text"], "finish_reason": c.get("finish_reason"),
            "output_tokens": res.get("usage", {}).get("completion_tokens")}


def _quality(spec: dict) -> dict:
    from huggingface_hub import snapshot_download

    weights_vol.reload()
    data_vol.reload()
    os.environ["HF_HUB_OFFLINE"] = "1"
    m = {**get_model(spec["model"]), **spec["checkpoint"]}
    out = Path("/data/runs") / spec["run_id"]
    out.mkdir(parents=True, exist_ok=True)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    snap = snapshot_download(m["repo"], revision=m["revision"], ignore_patterns=IGNORE,
                             local_files_only=True)
    cmd = serve_cmd(m, snap, spec["mode"], spec["batched_tokens"], spec["extra_args"])
    items = []
    for s in spec["sets"]:
        path = Path("/data/prompts") / slug(spec["model"]) / f"{s}.jsonl"
        items += [{**json.loads(line), "set": s} for line in path.open()]
    refs = load_answers(LONGBENCH_ZIP, {r["id"] for r in items})
    args = {**spec, "gpu": smi, "serve_cmd": cmd, "vllm_version": VLLM_VERSION,
            "max_new_tokens": MAX_NEW_TOKENS, "concurrency": CONCURRENCY,
            "started_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    rows, ready = [], False
    log_path = out / "vllm.log"
    with log_path.open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, **(spec.get("env") or {})})
        try:
            ready = _wait_ready(proc)
            if ready:
                with ThreadPoolExecutor(CONCURRENCY) as pool:
                    outs = list(pool.map(lambda r: _ask(m["repo"], r["prompt"]), items))
                for r, o in zip(items, outs):
                    rows.append({"id": r["id"], "set": r["set"], "task": r["id"].split("/")[0],
                                 "prompt_tokens": r["prompt_tokens"], **o,
                                 "answers": refs[r["id"]], "f1": score(o["text"], refs[r["id"]])})
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
    args["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    files = {"vllm.log": log_path.read_text(), "args.json": json.dumps(args, indent=1),
             "answers.jsonl": "".join(json.dumps(r) + "\n" for r in rows)}
    for name, text in files.items():
        (out / name).write_text(text)
    data_vol.commit()
    return {"run_id": spec["run_id"], "status": "ready" if ready else "failed", "gpu": smi,
            "rows": rows, "files": files}


GPU_KW = dict(gpu="A10", cpu=8, memory=32768, timeout=2 * 3600,
              volumes={"/weights": weights_vol, "/data": data_vol})


@app.function(image=image.add_local_python_source("modal_app"), **GPU_KW)
def quality(spec: dict) -> dict:
    return _quality(spec)


@app.function(image=image_flashinfer.add_local_python_source("modal_app"), **GPU_KW)
def quality_flashinfer(spec: dict) -> dict:
    return _quality(spec)


@app.function(image=image_ple.add_local_python_source("modal_app"), **GPU_KW)
def quality_ple(spec: dict) -> dict:
    return _quality(spec)


QUALITY_RUNNERS = {"base": quality, "flashinfer": quality_flashinfer, "ple": quality_ple}


# ---------- local ----------

def table_rows(spec: dict, res: dict) -> list[dict]:
    base = {"arm": spec["arm"], "config": spec["config"], "checkpoint": spec["checkpoint"]["repo"],
            "revision": spec["checkpoint"]["revision"], "image": spec["image"],
            "extra_args": " ".join(spec["extra_args"]), "gpu": res["gpu"],
            "status": res["status"], "run_id": spec["run_id"]}
    out = []
    for s in spec["sets"]:
        mine = [r for r in res["rows"] if r["set"] == s]
        for task in sorted({r["task"] for r in mine}) + ["all"]:
            rs = [r for r in mine if task in ("all", r["task"])]
            out.append({**base, "set": s, "task": task, "n": len(rs),
                        "f1": round(100 * sum(r["f1"] for r in rs) / len(rs), 2),
                        "stopped": sum(r["finish_reason"] == "stop" for r in rs),
                        "mean_output_tokens": round(sum(r["output_tokens"] or 0 for r in rs) / len(rs), 1)})
    return out


def summarize(answers: dict[str, list[dict]], ref: str) -> str:
    """Markdown: F1 per arm, set and task, and each arm minus ref on the same prompts."""
    lines = [f"# Gemma 4 E2B answer quality (LongBench qa_f1, x100), vs {ref}", "",
             "| Set | Task | Arm | n | F1 | Δ vs ref | 95% CI | Same answer as ref |",
             "|---|---|---|---:|---:|---:|---|---:|"]
    by = {a: {(r["set"], r["id"]): r for r in rows} for a, rows in answers.items()}
    sets = sorted({r["set"] for rows in answers.values() for r in rows})
    for s in sets:
        tasks = sorted({r["task"] for rows in answers.values() for r in rows if r["set"] == s})
        for task in tasks + ["all"]:
            for a in answers:
                keys = [k for k, r in by[a].items() if k[0] == s and task in ("all", r["task"])]
                f1 = 100 * sum(by[a][k]["f1"] for k in keys) / len(keys)
                cell = ["", "", ""]
                if a != ref and ref in by:
                    shared = [k for k in keys if k in by[ref]]
                    d = [100 * (by[a][k]["f1"] - by[ref][k]["f1"]) for k in shared]
                    lo, hi = paired_bootstrap(d)
                    same = sum(by[a][k]["text"].strip() == by[ref][k]["text"].strip() for k in shared)
                    cell = [f"{sum(d) / len(d):+.2f}", f"[{lo:+.2f}, {hi:+.2f}]",
                            f"{same} of {len(shared)}"]
                lines.append(f"| {s} | {task} | {a} | {len(keys)} | {f1:.2f} | " + " | ".join(cell) + " |")
    return "\n".join(lines) + "\n"


@app.local_entrypoint()
def quality_main(arms: str = DEFAULT_ARMS, sets: str = "long,short", ref: str = "fast-prefill",
         batched_tokens: int = 8192):
    g = importlib.import_module("06_gemma_arms")
    specs = []
    for name in arms.split(","):
        a = g.ARMS[name]
        if a["image"] not in QUALITY_RUNNERS:
            raise ValueError(f"no quality runner for image {a['image']!r}")
        tag = "profiled-b{}-{}".format(batched_tokens, name.replace("+", "-").replace("@", "-"))
        specs.append({"run_id": run_id("quality", MODEL, tag), "model": MODEL, "mode": "profiled",
                      "arm": name, "image": a["image"], "checkpoint": g.checkpoint(a),
                      "config": g.config_id(a, batched_tokens), "batched_tokens": batched_tokens,
                      "extra_args": a["args"], "env": a.get("env") or {},
                      "sets": sets.split(",")})
    calls = [QUALITY_RUNNERS[s["image"]].spawn(s) for s in specs]
    for call, spec in zip(calls, specs):
        res = call.get()
        base = HERE / "results" / "runs" / res["run_id"]
        base.mkdir(parents=True, exist_ok=True)
        for name, text in res["files"].items():
            (base / name).write_text(text)
        rows = table_rows(spec, res) if res["rows"] else [
            {"arm": spec["arm"], "config": spec["config"], "set": "", "task": "",
             "status": res["status"], "run_id": spec["run_id"]}]
        for r in rows:
            print(r)
        upsert_csv(HERE / "results" / "quality.csv", rows, KEY)
    write_summary(ref)


def write_summary(ref: str) -> None:
    """From the newest run of each arm in results/quality.csv."""
    latest = {}
    for r in csv.DictReader((HERE / "results" / "quality.csv").open()):
        if r.get("status") == "ready":
            latest[r["arm"]] = r["run_id"]
    answers = {a: [json.loads(line) for line in
                   (HERE / "results" / "runs" / rid / "answers.jsonl").open()]
               for a, rid in latest.items()}
    if ref in answers:
        answers = {ref: answers.pop(ref), **answers}
    (HERE / "results" / "quality_summary.md").write_text(summarize(answers, ref))
