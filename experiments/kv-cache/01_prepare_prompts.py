"""Step 1: download pinned weights, fetch LongBench once, build prompts per model.

    modal run 01_prepare_prompts.py                     # weights for all 15, prompts for the 6 picked
    modal run 01_prepare_prompts.py --models "Qwen3 1.7B" --prompts-for "Qwen3 1.7B"

Prompts are built only for models whose download worked. Saves
results/prompts/<model>.json (counts, token range, chosen ids).
"""
import json

from modal_app import HERE, app, download, fetch_longbench, prepare_prompts, select, slug


@app.local_entrypoint()
def main(models: str = "all", prompts_for: str = "picked"):
    names = [m["name"] for m in select(models)]
    failed = set()
    for name, r in zip(names, list(download.map(names, return_exceptions=True))):
        print("download:", name, r)
        if isinstance(r, BaseException):
            failed.add(name)
    print("longbench:", fetch_longbench.remote())

    todo = [m["name"] for m in select(prompts_for) if m["name"] not in failed]
    for name, stats in zip(todo, list(prepare_prompts.map(todo, return_exceptions=True))):
        if isinstance(stats, BaseException):
            print("prompts failed:", name, stats)
            continue
        out = HERE / "results" / "prompts" / f"{slug(name)}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(stats, indent=1))
        lo, sh = stats["long"], stats["short"]
        print(f"prompts {name}: long {lo['kept']} ({lo['min_tokens']}-{lo['max_tokens']} tokens), "
              f"short {sh['kept']} ({sh['min_tokens']}-{sh['max_tokens']} tokens)")
