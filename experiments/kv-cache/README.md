# KV cache: predicted vs measured

How much memory each conversation's KV cache takes decides how many conversations fit on one GPU. The post "What decides the size of a KV cache?" works this out from each model's config for 15 small open models on an A10G. This folder checks those numbers against vLLM on a real A10G and measures what the difference does to decode speed.

Status: run on 2026-12-30. Findings are in [`RESULTS.md`](RESULTS.md), the plan and methods in [`PLAN.md`](PLAN.md), the models with the post's predictions in [`models.yaml`](models.yaml), and options not run yet in [`FOLLOWUPS.md`](FOLLOWUPS.md).

## Tests

1. **Capacity check** (all 15 models): start vLLM and read the cache size and maximum concurrency it reports.
2. **Fill test** (6 models): send the predicted number of 8K-token chats at once and record how many run, wait or get paused.
3. **Decode sweep** (6 models): 1, 4, 16, 64 and the most chats that fit, at about 1K and 8K tokens; time between tokens and total tokens per second.
4. **Gemma 4 E2B options** (`06_gemma_arms.py`, not in the plan): serving flags, attention kernels, CUDA graph sizes, embedding offload and Google's quantized checkpoints, each on its own server.
5. **Answer quality** (`07_quality.py`, not in the plan): LongBench question answering for the BF16 and quantized Gemma 4 E2B options.

## Run it

From this folder, with the Modal client logged in (`modal profile current`):

```bash
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q tests          # helpers only, no GPU
.venv/bin/modal run 01_prepare_prompts.py    # weights for all 15, prompts for the 6 picked
.venv/bin/modal run 02_capacity.py           # all 15, pinned and default
.venv/bin/modal run 03_fill.py               # the 6 picked
.venv/bin/modal run 04_decode_sweep.py       # the 6 picked
.venv/bin/modal run 06_gemma_arms.py         # Gemma 4 E2B options; --arms and --suite pick what runs
.venv/bin/modal run 07_quality.py            # answer quality for Gemma 4 E2B options
.venv/bin/python 05_analyze.py               # tables, no GPU
```

Scripts 01 to 04 take `--models` (`all`, `picked`, or names such as `"Qwen3 1.7B"`). Weights, prompts and full benchmark files stay on the Modal Volumes `kv-cache-weights` and `kv-cache-data`; summaries and logs come back to `results/`.

## Results

See [`RESULTS.md`](RESULTS.md). Raw rows are in `results/*.csv`, per-run logs in `results/runs/`, and `05_analyze.py` rebuilds the tables in `results/summary.md`. Quality scores are in `results/quality.csv` and `results/quality_summary.md`.
