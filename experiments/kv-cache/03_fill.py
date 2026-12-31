"""Step 3: fill test. Send N long (8K) prompts at once and record how many run,
wait or get paused. N = the post's chats_8k, then vLLM's max concurrency from
results/capacity.csv. Uses pinned mode if vLLM started that way, else profiled.

    modal run 03_fill.py                          # the 6 picked models
    modal run 03_fill.py --models "Qwen3 1.7B" --counts 19
    modal run 03_fill.py --models "LFM3-1.7B" --batched-tokens 8192

Upserts results/fill.csv. With --batched-tokens N, vLLM reads up to N prompt
tokens per step instead of 2,048, the max concurrency comes from that server's
own startup log, and rows go to results/fill_bN.csv.
"""
from modal_app import app, capacity_for, collect, run_id, select, startup_cols

FIELDS = ("returncode", "completed", "failed", "sampled_peak_running", "sampled_peak_waiting",
          "sampled_peak_kv_cache_usage", "preemptions", "over_capacity", "all_outputs_full",
          "repeats_prompts", "duration", "median_ttft_ms", "p99_ttft_ms", "median_itl_ms",
          "p99_itl_ms", "output_throughput", "sampler_errors")


def to_rows(spec, res):
    return [{"model": spec["model"], "mode": spec["mode"], "chats_sent": p["num_prompts"],
             "status": res["status"], **startup_cols(spec, res),
             **{k: p.get(k) for k in FIELDS}, "run_id": spec["run_id"]}
            for p in res["points"]] or [{"model": spec["model"], "mode": spec["mode"],
                                         "status": res["status"], "run_id": spec["run_id"]}]


@app.local_entrypoint()
def main(models: str = "picked", counts: str = "", batched_tokens: int = 0):
    specs = []
    for m in select(models):
        cap = capacity_for(m["name"])
        if cap is None:
            print(f"skip {m['name']}: no ready row in results/capacity.csv (run 02 first)")
            continue
        point = lambda n: {"name": f"fill-{n}", "prompts": "long", "num_prompts": n,
                           "concurrency": None}
        if counts:
            points = [point(int(c)) for c in counts.split(",")]
        elif batched_tokens:
            points = [point(m["post"]["chats_8k"]), {**point("max"), "at_max": True}]
        else:
            points = [point(n) for n in sorted({m["post"]["chats_8k"], cap["max_concurrency"]})]
        tag = f"b{batched_tokens}" if batched_tokens else ""
        specs.append({"run_id": run_id("fill", m["name"], "-".join(x for x in (cap["mode"], tag) if x)),
                      "model": m["name"], "mode": cap["mode"],
                      "batched_tokens": batched_tokens or None, "points": points})
    table = f"fill_b{batched_tokens}" if batched_tokens else "fill"
    collect(specs, table, ("model", "chats_sent"), to_rows)
