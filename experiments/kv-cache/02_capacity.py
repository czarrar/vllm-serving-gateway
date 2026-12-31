"""Step 2: capacity check. Start vLLM, read its cache size and maximum
concurrency at 8,192 tokens, stop. No traffic.

    modal run 02_capacity.py                                   # all 15, both modes
    modal run 02_capacity.py --models "Qwen3 1.7B" --modes pinned

Modes: pinned (cache budget = the post's cache_left_gib) and profiled (vLLM
measures what is left at 0.9 GPU memory use). Upserts results/capacity.csv.
"""
from modal_app import app, collect, get_model, run_id, select


def to_rows(spec, res):
    s, post = res["startup"], get_model(spec["model"])["post"]
    mib = s.get("mib_per_chat")
    return [{"model": spec["model"], "mode": spec["mode"], "status": res["status"],
             "post_mib_per_8k_chat": post["mib_per_8k_chat"], "post_chats_8k": post["chats_8k"],
             "kv_cache_gib": s.get("kv_cache_gib"), "kv_cache_tokens": s.get("kv_cache_tokens"),
             "max_concurrency_8k": s.get("max_concurrency"),
             "mib_per_8k_chat": round(mib, 1) if mib else None,
             "measured_over_post": round(mib / post["mib_per_8k_chat"], 3) if mib else None,
             "post_weights_gib": post["weights_gib"], "weights_gib": s.get("weights_gib"),
             "cuda_graph_gib": s.get("cuda_graph_gib"), "gpu": res["gpu"],
             "run_id": spec["run_id"]}]


@app.local_entrypoint()
def main(models: str = "all", modes: str = "pinned,profiled"):
    specs = [{"run_id": run_id("capacity", m["name"], mode), "model": m["name"], "mode": mode,
              "points": []}
             for m in select(models) for mode in modes.split(",")]
    collect(specs, "capacity", ("model", "mode"), to_rows)
