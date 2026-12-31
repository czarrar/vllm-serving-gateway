"""Tables for RESULTS.md, from results/*.csv only (no GPU, no Modal).

    .venv/bin/python 05_analyze.py

Writes results/summary.md: capacity vs the post (all 15), fill test and decode
sweep (6 picked), calculated memory bandwidth per decode point, and, if
results/fill_b*.csv or decode_b*.csv exist, vLLM's default prompt chunk (2,048
tokens per step) against the larger one in those runs, and, if results/gemma_arms.csv
exists, the Gemma 4 E2B serving options from 06_gemma_arms.py.
"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).parent
RES = HERE / "results"
GIB = 1024**3
PEAK_GBPS = 600  # A10 / A10G spec sheet


def rows(name: str) -> list[dict]:
    return list(csv.DictReader((RES / f"{name}.csv").open()))


def f(v, nd=1):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return ""
    return f"{x:,.{nd}f}" if nd else f"{round(x):,}"


def table(head: list[str], body: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in body]
    return "\n".join(out)


def chunk_md(by: dict) -> str:
    """Default chunk rows next to --max-num-batched-tokens rows, for the models rerun.
    Rerun rows use their own server's startup numbers, not capacity.csv."""
    parts = []
    for path in sorted(RES.glob("fill_b*.csv")):
        new = [r for r in rows(path.stem) if r.get("sampled_peak_running")]
        ms = {r["model"] for r in new}
        old = [r for r in rows("fill") if r["model"] in ms]
        body = []
        for r in sorted(old + new, key=lambda r: (r["model"], int(r["chats_sent"]),
                                                  r.get("max_num_batched_tokens") or "")):
            c = by[(r["model"], r["mode"])]
            gib = float(r.get("vllm_kv_cache_gib") or c["kv_cache_gib"])
            use = float(r["sampled_peak_kv_cache_usage"])
            body.append([r["model"], f(r.get("max_num_batched_tokens"), 0) or "2,048 (default)",
                         r["chats_sent"], f(r["vllm_max_concurrency_8k"]),
                         f(r["sampled_peak_running"], 0), f(r["sampled_peak_waiting"], 0),
                         f(use * 100, 0) + "%", f(gib, 2),
                         f(use * gib * 1024 / float(r["sampled_peak_running"]), 0),
                         f(r["preemptions"], 0), r["all_outputs_full"], f(r["median_itl_ms"]),
                         f(r["output_throughput"], 0)])
        parts.append(f"### Fill test ({path.stem})\n\n" + table(
            ["Model", "Prompt chunk", "Chats sent", "vLLM says fit", "Peak running",
             "Peak waiting", "Peak cache use", "Cache GiB", "MiB per running chat",
             "Preemptions", "All 256 tokens", "Median ITL ms", "Output tok/s"], body))
    for path in sorted(RES.glob("decode_b*.csv")):
        new = [r for r in rows(path.stem) if r.get("sampled_peak_running")]
        keys = {(r["model"], r["prompts"]) for r in new}
        old = [r for r in rows("decode") if (r["model"], r["prompts"]) in keys
               and int(r["concurrency"]) >= min(int(n["concurrency"]) for n in new)]
        body = []
        for r in sorted(old + new, key=lambda r: (r["model"], r["prompts"], int(r["concurrency"]),
                                                  r.get("max_num_batched_tokens") or "")):
            c = by[(r["model"], r["mode"])]
            fit = r.get("vllm_max_concurrency_8k") or c["max_concurrency_8k"]
            body.append([r["model"], r["prompts"], f(r.get("max_num_batched_tokens"), 0) or "2,048 (default)",
                         r["concurrency"], f(fit), f(r["sampled_peak_running"], 0),
                         f(float(r["sampled_peak_kv_cache_usage"]) * 100, 0) + "%",
                         f(r["preemptions"], 0), r["all_outputs_full"], f(r["median_ttft_ms"], 0),
                         f(r["median_itl_ms"]), f(r["p99_itl_ms"]), f(r["output_throughput"], 0),
                         "yes" if r["over_capacity"] == "True" else ""])
        parts.append(f"### Decode sweep ({path.stem})\n\n" + table(
            ["Model", "Prompts", "Prompt chunk", "Concurrency", "vLLM says fit (8K)",
             "Peak running", "Peak cache use", "Preemptions", "All 256 tokens",
             "Median TTFT ms", "Median ITL ms", "p99 ITL ms", "Output tok/s", "Over capacity"],
            body))
    if not parts:
        return ""
    return ("\n\n## Prompt chunk: default vs larger\n\nvLLM reads at most 2,048 prompt tokens "
            "per step by default; the rerun rows raise that with --max-num-batched-tokens. "
            "Their \"vLLM says fit\" and cache GiB come from each rerun server's own startup log. "
            "MiB per running chat = peak cache use × cache GiB × 1,024 / peak running.\n\n"
            + "\n\n".join(parts))


ARM_ORDER = ["base", "fast-prefill", "flashinfer", "flashinfer+fast-prefill", "ple-offload",
             "ple-offload+fast-prefill", "triton-fp@fi-image", "fi-fp-cap64", "fi-fp-cap128",
             "fi-fp-cap256", "fi-fp-sparse128", "fi-fp-decode-only", "w4a16+fast-prefill",
             "mobile+fast-prefill", "fi-fp-decode-only-cap64", "fi-fp-cap64+ple",
             "fi-fp-sparse128+ple", "triton-fp@fi-image-nofisampler", "fi-fp-cap64-nofisampler",
             "fi-fp-cap64-nofisampler+ple", "w4a16+ple+fast-prefill", "mobile+fi-cap64-nofis"]


def _texts(run_id: str) -> list[str] | None:
    path = RES / "runs" / run_id / "check-c8" / "bench.json"
    return json.loads(path.read_text()).get("generated_texts") if path.exists() else None


def _shared(a: str, b: str) -> float:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n / max(len(a), len(b), 1)


def aligned_mib_per_chat(run_id: str, point: str, cache_gib: float) -> float | None:
    """Cache MiB per running chat from one sampler row (the one with the highest
    cache use), so use and running come from the same moment."""
    path = RES / "runs" / run_id / point / "vllm_metrics.csv"
    if not path.exists() or not cache_gib:
        return None
    samples = [(float(r["kv_cache_usage"]), float(r["running"]))
               for r in csv.DictReader(path.open()) if float(r["running"] or 0) > 0]
    if not samples:
        return None
    use, run = max(samples)
    return use * cache_gib * 1024 / run


def _label(r: dict, multi: set) -> str:
    """Arm name, plus its config hash when the arm has rows from more than one
    configuration, plus the replicate when it is not the first."""
    lab = r["arm"] + (f" [{r.get('config')}]" if r["arm"] in multi else "")
    return lab + (f" r{r['replicate']}" if str(r.get("replicate") or "0") != "0" else "")


def arms_md() -> str:
    """One row per arm configuration and point; outputs of the 8-prompt check
    compared with base."""
    if not (RES / "gemma_arms.csv").exists():
        return ""
    rs = rows("gemma_arms")
    rank = lambda a: ARM_ORDER.index(a) if a in ARM_ORDER else len(ARM_ORDER)  # noqa: E731
    cfgs: dict = {}
    for r in rs:
        cfgs.setdefault(r["arm"], set()).add(r.get("config"))
    multi = {a for a, c in cfgs.items() if len(c) > 1}
    groups: dict = {}
    for r in rs:
        groups.setdefault((r["arm"], r.get("config"), r.get("replicate") or "0"), []).append(r)
    order = sorted(groups, key=lambda k: (rank(k[0]), k[0], k[2], k[1] or ""))
    start, checks = [], []
    base_key = next((k for k in order if k[0] == "base" and k[2] == "0"), None)
    base_txt = _texts(groups[base_key][0]["run_id"]) if base_key else None
    for k in order:
        r = groups[k][0]
        gpu_mib = (r.get("gpu") or "").split(",")[-1].strip()
        start.append([_label(r, multi), r.get("checkpoint", "").split("/")[-1], r.get("image", ""), gpu_mib,
                      " ".join(x for x in (r.get("extra_args", ""), r.get("env", "")) if x),
                      r["status"], r.get("attention_backends", ""),
                      f(r.get("vllm_weights_gib"), 2), f(r.get("graph_pool_actual_gib"), 2),
                      f(r.get("capture_size_max"), 0), r.get("cudagraph_mode", ""),
                      f(r.get("vllm_kv_cache_gib"), 2), f(r.get("vllm_kv_cache_tokens"), 0),
                      f(r.get("vllm_max_concurrency_8k")), f(r.get("init_engine_secs"), 0)])
        txt = _texts(r["run_id"])
        if txt and base_txt and k != base_key:
            same = sum(x == y for x, y in zip(txt, base_txt))
            share = sum(_shared(x, y) for x, y in zip(txt, base_txt)) / len(base_txt)
            checks.append([_label(r, multi), f"{same} of {len(base_txt)}", f(share * 100, 0) + "%"])
    body = []
    pts = [r for r in rs if r.get("point") and not r["point"].startswith("check")]
    kind = {"fill": 0, "long": 1, "short": 2}
    pts.sort(key=lambda r: (kind.get(r["point"].split("-")[0], 3), int(r.get("concurrency") or 0),
                            rank(r["arm"]), r["arm"], r.get("replicate") or "0"))
    for r in pts:
        run = float(r["sampled_peak_running"] or 0)
        use = float(r["sampled_peak_kv_cache_usage"] or 0)
        gib = float(r.get("vllm_kv_cache_gib") or 0)
        al = aligned_mib_per_chat(r["run_id"], r["point"], gib)
        body.append([r["point"], _label(r, multi), f(run, 0), f(use * 100, 0) + "%",
                     f(al, 0) if al else (f(use * gib * 1024 / run, 0) if run else ""),
                     f(r["preemptions"], 0), r["all_outputs_full"], f(r["median_ttft_ms"], 0),
                     f(r.get("p99_ttft_ms"), 0), f(r["median_itl_ms"]), f(r["p99_itl_ms"]),
                     f(r["median_tpot_ms"]), f(r["output_throughput"], 0)])
    out = ("\n\n## Gemma 4 E2B serving options (gemma_arms)\n\nAll with 8,192-token prompt "
           "chunks, vLLM's own budget (0.9). Startup numbers come from each arm's server. "
           "Graph pool = vLLM's final 'CUDA graph pool memory (actual)' line.\n\n"
           + table(["Arm", "Checkpoint", "Image", "GPU memory", "Extra flags", "Status", "Attention backends",
                    "Weights GiB", "Graph pool GiB", "Largest graph", "Graph mode", "Cache GiB",
                    "Cache tokens", "vLLM says fit (8K)", "Engine start s"], start))
    if checks:
        out += ("\n\n### Outputs vs base\n\n8 long prompts, greedy, 256 tokens. Shared start = "
                "average share of characters before the first difference.\n\n"
                + table(["Arm", "Identical to base", "Shared start"], checks))
    if body:
        out += ("\n\n### Load\n\nMiB per running chat comes from the single sampler row with "
                "the highest cache use.\n\n" + table(
            ["Point", "Arm", "Peak running", "Peak cache use", "MiB per running chat", "Preemptions",
             "All 256 tokens", "Median TTFT ms", "p99 TTFT ms", "Median ITL ms", "p99 ITL ms",
             "Median TPOT ms", "Output tok/s"], body))
    return out


def main():
    cap = rows("capacity")
    by = {(r["model"], r["mode"]): r for r in cap}
    models = list(dict.fromkeys(r["model"] for r in cap))
    models.sort(key=lambda m: float(by.get((m, "profiled"), {}).get("measured_over_post") or 0))

    capbody = []
    for m in models:
        p, q = by.get((m, "pinned"), {}), by.get((m, "profiled"), {})
        capbody.append([m, f(p.get("post_mib_per_8k_chat"), 0), f(q.get("mib_per_8k_chat")),
                        f(q.get("measured_over_post"), 2) + "×", f(p.get("post_chats_8k"), 0),
                        f(p.get("max_concurrency_8k")), p.get("status", ""),
                        f(q.get("max_concurrency_8k")), f(q.get("weights_gib"), 2),
                        f(q.get("kv_cache_gib"), 2)])
    cap_md = table(["Model", "Post MiB/chat", "vLLM MiB/chat", "vLLM / post", "Post chats",
                    "Chats, post's budget", "That start", "Chats, vLLM's budget (0.9)",
                    "Weights GiB", "Cache GiB (0.9)"], capbody)

    fillbody = []
    for r in rows("fill"):
        c = by[(r["model"], r["mode"])]
        used_mib = float(r["sampled_peak_kv_cache_usage"]) * float(c["kv_cache_gib"]) * 1024
        per_chat = used_mib / float(r["sampled_peak_running"])
        fillbody.append([r["model"], r["mode"], r["chats_sent"], f(r["vllm_max_concurrency_8k"]),
                         f(r["sampled_peak_running"], 0), f(r["sampled_peak_waiting"], 0),
                         f(float(r["sampled_peak_kv_cache_usage"]) * 100, 0) + "%",
                         f(per_chat, 0), f(per_chat / float(c["post_mib_per_8k_chat"]), 2) + "×",
                         f(r["preemptions"], 0), r["all_outputs_full"], f(r["median_itl_ms"]),
                         f(r["output_throughput"], 0)])
    fill_md = table(["Model", "Budget", "Chats sent", "vLLM says fit", "Peak running",
                     "Peak waiting", "Peak cache use", "MiB per running chat", "vs post",
                     "Preemptions", "All 256 tokens", "Median ITL ms", "Output tok/s"], fillbody)

    dec = rows("decode")
    dec.sort(key=lambda r: (r["model"], r["prompts"] != "short", int(r["concurrency"])))
    decbody, bwbody = [], []
    for r in dec:
        c = by[(r["model"], r["mode"])]
        cache_gib = float(r["sampled_peak_kv_cache_usage"]) * float(c["kv_cache_gib"])
        read_gib = float(c["weights_gib"]) + cache_gib
        gbps = read_gib * GIB / 1e9 / (float(r["median_itl_ms"]) / 1000)
        flag = "yes" if r["over_capacity"] == "True" else ""
        decbody.append([r["model"], r["prompts"], r["concurrency"], f(r["sampled_peak_running"], 0),
                        f(r["median_ttft_ms"], 0), f(r["median_itl_ms"]), f(r["p99_itl_ms"]),
                        f(r["median_tpot_ms"]), f(r["output_throughput"], 0), flag])
        bwbody.append([r["model"], r["prompts"], r["concurrency"], f(read_gib, 2),
                       f(r["median_itl_ms"]), f(gbps, 0), f(gbps / PEAK_GBPS * 100, 0) + "%", flag])
    dec_md = table(["Model", "Prompts", "Concurrency", "Peak running", "Median TTFT ms",
                    "Median ITL ms", "p99 ITL ms", "Median TPOT ms", "Output tok/s",
                    "Over capacity"], decbody)
    bw_md = table(["Model", "Prompts", "Concurrency", "GiB read per step", "Median ITL ms",
                   "GB/s", "Of 600 GB/s", "Over capacity"], bwbody)

    out = RES / "summary.md"
    out.write_text(
        "# Summary tables\n\nMade by `05_analyze.py` from `results/*.csv`. Do not edit by hand.\n\n"
        "## Capacity (all 15)\n\nPer-chat cache is the same in both starts; the profiled one is shown. "
        "Sorted by vLLM / post.\n\n" + cap_md +
        "\n\n## Fill test\n\nMiB per running chat = peak cache use × cache size / peak running: "
        "what each chat held while running, prompt plus part of its answer.\n\n" + fill_md +
        "\n\n## Decode sweep\n\nITL = time between tokens; TPOT = time per output token "
        "after the first.\n\n" + dec_md +
        "\n\n## Calculated bandwidth\n\nWeights plus the cache in use at peak, divided by median "
        "time between tokens. Above 1 chat, many steps also read new prompts, so this understates "
        "decode-only bandwidth.\n\n" + bw_md + chunk_md(by) + arms_md() + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
