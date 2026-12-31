# Follow-ups

Options not run yet, with what each would answer. Costs are rough guesses from earlier runs on Modal's A10 (about $1 per GPU-hour); none of these has been approved. Findings so far are in [`RESULTS.md`](RESULTS.md).

## Gemma 4 E2B serving (RESULTS.md section 6)

| # | Option | What it answers | Rough cost |
|---|---|---|---|
| 1 | **Top-p/top-k run with `VLLM_USE_FLASHINFER_SAMPLER=0`** | Every test decoded greedily. Turning FlashInfer's sampler off frees 0.9 GiB, but the fallback sampler's cost under sampled decoding was not measured. | under $1 |
| 2 | **Repeat runs of the winners** (FlashInfer cap 64 sampler off, full suite; the same with the offload; mobile on FlashInfer) | Most options ran once, and the three FlashInfer + offload options differ by only 1 to 2%. | $1 to 2 |
| 3 | **Quality score for w4a16 with the offload** | It gets almost mobile's cache (14.88 GiB) and w4a16 lost less quality than mobile, but this setup was never scored. | under $0.5 |
| 4 | **Quantized checkpoints with FlashInfer plus the offload** | w4a16 + FlashInfer cap 64 + offload was not run. It may combine w4a16's smaller quality loss with mobile's room and FlashInfer's speed. | under $1 |
| 5 | **Where mobile's 2wikimqa drop comes from** | Mobile lost 7 F1 points on 2wikimqa (67 prompts). Mobile quantizes the output layer (Humming kernel); w4a16 keeps it in BF16 (both from the startup logs); a run with a BF16 output layer would test that. | $1, plus code |
| 6 | **Does mobile's int8 activation scheme run on the A10?** | The log shows only weight-only kernels. Reading vLLM 0.36's compressed-tensors code would confirm it. | no GPU |
| 7 | **FULL_DECODE_ONLY graphs, repeat** | Cap 64 + `cudagraph_mode` FULL_DECODE_ONLY kept 0.68 GiB more cache and was fastest at 64 at once (824 tokens/s), from one screen run. | under $1 |
| 8 | **Multi-token prediction** | Gemma 4's draft-model ("assistant") speculative decoding with 1 or 2 draft tokens at 1, 4 and 16 chats: accepted tokens per step and time per output token. Most likely to help single-chat speed. If prompt reading gets slower, vLLM PRs 69275 and 69941 cut the draft model's work on prompt tokens. | $1 to 3 |
| 9 | **Arrival-rate sweep** | All tests so far send a fixed number of chats at once. Sending at steady rates near saturation, with prompt chunks of 2,048, 4,096 and 8,192, would count requests that finish within a latency target. A warm-prefix (multi-turn) workload with prefix caching on is a separate run. | $2 to 4 |
| 10 | **Port vLLM PR 70313** (open) | With fast prefill, the last 20 layers only process the tokens that produce the next token, but 0.36 builds their per-layer embedding inputs for every prompt token. The PR builds them after picking those tokens. It reports +0.86% throughput (E4B on AMD, within a stack of changes), so the gain here is likely within noise. Needs a patched image and an exact-output check. | $1 to 2, plus code |

## Across models (RESULTS.md sections 1 to 5)

| # | Option | What it answers | Rough cost |
|---|---|---|---|
| 11 | **Answer quality across the six picked models** | Sections 1 to 5 measured memory and speed only; PLAN.md left quality out on purpose. `07_quality.py` could score each model on the same LongBench questions, but a fair comparison across model families needs each model's chat template, a task prompt and longer answers than the current 32 tokens. | $2 to 4, plus code |
| 12 | **Decode at what really fits** | With 8,192-token chunks, run decode points near 160 chats for Gemma 4 E2B and near 100 for LFM3; the "max" points used vLLM's lower startup estimate (62 and 70). | $1 to 2 |
| 13 | **Short-prompt maximum for hybrid models** | The estimate (cache tokens / 1,024) was too high for Qwen3.5 2B: asked for 512, it ran 441. | under $1 |
| 14 | **LFM3 and MiniCPM5 puzzles** | Why LFM3 uses 1.65 times the post's cache while running, and why MiniCPM5 reads prompts slowly. Mostly reading vLLM source. | no GPU |
| 15 | **Plots, power draw, profiler** | From the plan: plots, power analysis from the recorded `gpu.csv`, and the optional PyTorch profiler runs. | no GPU for the first two |
