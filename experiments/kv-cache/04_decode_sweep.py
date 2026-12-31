"""Step 4: decode sweep. 1, 4, 16, 64 and the most chats that fit, for short
(~1K) and long (8K) prompts, 256 output tokens each.

    modal run 04_decode_sweep.py
    modal run 04_decode_sweep.py --models "Qwen3 1.7B" --levels 1,4
    modal run 04_decode_sweep.py --models "LFM3-1.7B" --levels 16,64,max --lengths long --batched-tokens 8192

"Most that fit" comes from vLLM's own count at startup: max concurrency at 8K
for long, cache tokens / 1,024 for short, both capped at max-num-seqs (512).
The short estimate assumes every layer's cache grows with length, so for the
windowed and hybrid models it can be too high; over_capacity marks any point
where chats were paused or never all ran at once. Each point sends max(3 x concurrency, 16)
prompts; prompts repeat once the pool runs out (prefix caching is off, so a
repeat costs the same as a new prompt). Upserts results/decode.csv.

With --batched-tokens N, vLLM reads up to N prompt tokens per step instead of
2,048, "most that fit" comes from that server's own startup log, and rows go to
results/decode_bN.csv.
"""
from modal_app import MAX_NUM_SEQS, app, capacity_for, collect, run_id, select, startup_cols

FIELDS = ("returncode", "num_prompts", "unique_prompts", "completed", "failed",
          "all_outputs_full", "sampled_peak_running", "sampled_peak_waiting",
          "sampled_peak_kv_cache_usage", "preemptions", "over_capacity", "duration",
          "output_throughput", "median_ttft_ms", "p99_ttft_ms", "median_tpot_ms", "p99_tpot_ms",
          "median_itl_ms", "p99_itl_ms", "sampler_errors")


def to_rows(spec, res):
    return [{"model": spec["model"], "mode": spec["mode"], "prompts": p["prompts"],
             "concurrency": p["concurrency"], "status": res["status"], **startup_cols(spec, res),
             **{k: p.get(k) for k in FIELDS}, "run_id": spec["run_id"]}
            for p in res["points"]] or [{"model": spec["model"], "mode": spec["mode"],
                                         "status": res["status"], "run_id": spec["run_id"]}]


@app.local_entrypoint()
def main(models: str = "picked", levels: str = "1,4,16,64,max", lengths: str = "short,long",
         batched_tokens: int = 0):
    specs = []
    for m in select(models):
        cap = capacity_for(m["name"])
        if cap is None:
            print(f"skip {m['name']}: no ready row in results/capacity.csv (run 02 first)")
            continue
        most = {"long": cap["max_concurrency"], "short": cap["kv_cache_tokens"] // 1024}
        points = []
        for length in lengths.split(","):
            if batched_tokens:  # sized in the container from this server's startup log
                points += [{"name": f"{length}-c{lv}", "prompts": length, "num_prompts": None,
                            "concurrency": lv, "at_max": True} if lv == "max" else
                           {"name": f"{length}-c{lv}", "prompts": length,
                            "num_prompts": max(3 * int(lv), 16), "concurrency": int(lv)}
                           for lv in levels.split(",")]
                continue
            cmax = max(1, min(MAX_NUM_SEQS, most[length]))
            asked = {cmax if lv == "max" else int(lv) for lv in levels.split(",")}
            dropped = sorted(c for c in asked if c > cmax)
            if dropped:
                print(f"{m['name']} {length}: skipping {dropped}, above the {cmax} that fit")
            for c in sorted(c for c in asked if c <= cmax):
                points.append({"name": f"{length}-c{c}", "prompts": length,
                               "num_prompts": max(3 * c, 16), "concurrency": c})
        tag = f"b{batched_tokens}" if batched_tokens else ""
        specs.append({"run_id": run_id("decode", m["name"], "-".join(x for x in (cap["mode"], tag) if x)),
                      "model": m["name"], "mode": cap["mode"],
                      "batched_tokens": batched_tokens or None, "points": points})
    table = f"decode_b{batched_tokens}" if batched_tokens else "decode"
    collect(specs, table, ("model", "prompts", "concurrency"), to_rows)
