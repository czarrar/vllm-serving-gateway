# Plan: KV cache, predicted vs measured

## Question

The post "What decides the size of a KV cache?" predicts, from each model's config, how much cache one 8,192-token chat needs and how many such chats fit on an A10G. Two questions:

1. Does vLLM's real cache size and concurrency match those predictions?
2. What does a smaller cache buy in decode speed?

## Predictions

- **Capacity:** the post's numbers, copied into [`models.yaml`](models.yaml) under `post`. They range from 2 chats at once (Olmo 3 7B) to 216 (Gemma 4 E2B).
- **Where vLLM might differ:**
  - Hybrid models (Qwen3.5, LFM3): vLLM pads memory pages so the linear-attention or convolution state lines up with the attention pages, which can make the cache per chat larger than the formula says.
  - Sliding windows and shared caches (Gemma 4, LFM3, Olmo 3): the savings count only if vLLM frees tokens that leave the window and lets layers share a cache.
  - The 20 GiB budget: vLLM takes its working memory and CUDA graphs out first, so less may be left for cache.
- **Decode speed:** each step reads the weights plus the cache of every running chat. With the cache full, that is about 20 GiB per step for every model, so time per step should be similar across models (about 35 ms at the A10G's 600 GB/s peak), and total tokens per second should grow with the number of chats running at once. Real kernels reach maybe 60 to 80% of peak. Gemma 4's per-layer embedding tables are looked up row by row, not read in full each step, so it may run faster than its weight size suggests.

## Setup

- **GPU:** Modal's `A10` type, personal course account. The smoke test showed it is the full NVIDIA A10 (driver 620.70.10, 23,028 MiB), not AWS's A10G. Both have 24 GB and 600 GB/s, so cache sizes and the decode predictions carry over. Each run records the GPU name and driver.
- **Engine:** `vllm==0.36.0` for every model. All 15 architectures are in its model list; whether the memory savings work is what the capacity check finds out.
- **Weights:** downloaded once by a CPU-only Modal function into a Modal Volume, pinned to the revisions in `models.yaml`. No Hugging Face license needs accepting; a token only avoids download limits.
- **Benchmark client:** `vllm bench serve` in the same container as vLLM, so internet round trips do not touch the latency numbers.

### Shared vLLM settings

| Setting | Why |
| --- | --- |
| `--max-model-len 8192` | The post's 8K chat |
| `--max-num-seqs 512` | vLLM caps an A10G at 256 requests at once by default; short prompts could pass that |
| Prefix caching off | A shared prompt start would share cache memory and inflate concurrency |
| Cache stored at 16-bit (`--kv-cache-dtype auto`) | Matches the post |
| `--language-model-only` for Gemma 4, Qwen3.5 and Ministral 3 | They have vision encoders; the post counts text weights only |
| `--no-enable-extensible-kv-cache` | vLLM 0.36 by default grows the cache after warmup to fill the GPU (memory use 1.0). Turning that off sizes the cache once at startup, from a fixed budget, and logs it |
| Hugging Face format for the two Mistral models (`--tokenizer-mode hf --config-format hf --load-format safetensors`) | Their repos also ship Mistral's own format, which vLLM would otherwise prefer |
| Default chunked prefill (2,048 tokens per step on an A10G) | Kept as is and recorded |

Each run saves its full command, vLLM version, GPU name and driver in `args.json`.

## Data

One dataset: [LongBench](https://huggingface.co/datasets/zai-org/LongBench), its three multi-document question sets. Each prompt is a question plus about 10 numbered passages ("Passage 1:", "Passage 2:", ...).

| Set | Prompts | Median length (words) |
| --- | ---: | ---: |
| HotpotQA | 200 | 10,085 |
| 2WikiMQA | 200 | 4,192 |
| MuSiQue | 200 | 11,559 |

`01_prepare_prompts.py` builds a pool of all 600 and trims it per model, with that model's tokenizer and chat template (thinking off where the template supports it):

- **Long:** the passages are cut at a word boundary so the whole prompt, chat template included, is as close to 7,936 tokens as possible without going over, leaving 256 for the answer (8,192 total). Prompts whose full text is under 98% of the budget are left out of the long set (some 2WikiMQA prompts are too short).
- **Short:** the same prompts cut to 768 tokens (1,024 total). Answer quality is not measured, so cutting mid-passage is fine.

Token counts are measured the way vLLM's benchmark client and server count a text prompt: the chat-templated string, tokenized with special tokens. The JSONL holds the templated text, sent with `--skip-chat-template`.

Every request generates exactly 256 tokens (end-of-text ignored), so every model does the same amount of decoding. The LongBench text is not committed; the chosen prompt IDs and seed are. License: MIT for LongBench, with the HotpotQA-based parts under CC BY-SA 4.0.

## Tests

### 1. Capacity check (all 15 models)

Two starts per model, no traffic:

- **a. Budget pinned to the post's:** `--kv-cache-memory-bytes` set to `cache_left_gib`. vLLM's cache size in tokens and "maximum concurrency" at 8,192 tokens test the per-chat cache math alone.
- **b. Profiled:** `--gpu-memory-utilization 0.9` (0.9 of the A10's 22.3 GiB is about the post's 20 GiB). vLLM measures what is left for cache after weights, working memory and CUDA graphs.

Recorded from the startup log: memory for weights, CUDA graphs and cache; cache size in tokens; maximum concurrency at 8,192 tokens. If 1a does not fit on the GPU (Gemma 4 E2B needs 20 GiB plus working memory), its row says so, and tests 2 and 3 use 1b for that model.

### 2. Fill test (6 picked models)

Send all long prompts at once, at two counts: the post's `chats_8k`, then vLLM's maximum concurrency from test 1. Recorded: peak chats running, chats waiting, preemptions (chats paused to free memory), peak cache usage.

### 3. Decode sweep (6 picked models)

`vllm bench serve` at 1, 4, 16, 64 and the most chats that fit, for long and short prompts, with 3 times as many prompts as chats at once (at least 16). Prompts repeat once the pool runs out; with prefix caching off, a repeat costs the same as a new prompt. "Most that fit" comes from vLLM's startup count: maximum concurrency at 8K for long, cache tokens / 1,024 for short, both capped at 512. The short estimate assumes every layer's cache grows with length, so it can be too high for the windowed and hybrid models; any point where chats were paused, or where fewer chats ever ran at once than the target, is marked `over_capacity`. Waiting alone is normal: vLLM reads prompts 2,048 tokens a step, so in the smoke test 19 chats of 8K took about 11 seconds to all start. Recorded: time to first token, time per output token and time between tokens (median and p99), total output tokens per second, and whether every request produced all 256 tokens.

### Picked models

| Model | Design it represents |
| --- | --- |
| Qwen3 1.7B | Every layer cached, 8 key/value heads (baseline) |
| MiniCPM5 2B | Same design, only 2 key/value heads |
| LFM3-1.7B | Short convolutions, 256-token windows, 6 full-attention layers |
| Qwen3.5 2B | Linear attention plus 6 full-attention layers |
| Gemma 4 E2B | Sliding windows plus later layers reusing earlier layers' cache |
| Olmo 3 7B | 4,096-token windows, no head sharing; the largest cache |

## What gets recorded

| Source | What | How often |
| --- | --- | --- |
| vLLM startup log | Memory split, cache tokens, maximum concurrency | Once per start |
| vLLM `/metrics` | `vllm:kv_cache_usage_perc`, `num_requests_running`, `num_requests_waiting`, `num_preemptions`, `generation_tokens` | Every second, plus one reading right before and after each point for exact counter deltas |
| NVML (the library behind nvidia-smi) | Memory used, GPU busy %, memory busy %, power | Every half second |
| `vllm bench serve` | Time to first token and between tokens per request, percentiles, total tokens per second | End of run |

Peaks from the one-a-second readings can miss a short spike, so the CSVs call them `sampled_peak_*`. Latency comes from the benchmark client, not from vLLM's histograms.

GPU memory used stays flat under load because vLLM reserves the whole cache at startup, so cache use comes from `kv_cache_usage_perc`, not from NVML.

No Prometheus or Grafana: these are short batch runs in a container that shuts down after, so `sampler.py` writes the same metrics to CSV files.

### Memory bandwidth

Measured bandwidth needs the GPU's hardware counters (Nsight Compute or DCGM profiling), and Modal turns these off by default: "GPU profiling is disabled by default. Please reach out to support@modal.com if you need GPU profiling" ([Modal GPU metrics](https://modal.com/docs/guide/gpu-metrics)). Without them:

- **Calculated bandwidth:** bytes read per step (weights plus the cache in use) divided by time between tokens, compared with the 600 GB/s peak.
- **Power draw** as a rough sign of how hard the GPU works (Modal's suggestion).
- **Optional:** vLLM's built-in PyTorch profiler at a few sweep points, to split step time between weight reads and attention. It times kernels and does not need the counters.

If Modal enables profiling on the account, add Nsight Compute on a few decode steps for measured DRAM throughput.

## Outputs

```
results/
  capacity.csv     one row per model and start (pinned, profiled): predicted vs measured
  fill.csv         one row per model and count
  decode.csv       one row per model, prompt length and concurrency
  runs/<date>-<test>-<model>/
    args.json  vllm.log  vllm_metrics.csv  gpu.csv  bench.json
plots/             made by 05_analyze.py from results/ only
```

Model weights and full prompt files stay on the Modal Volume.

## Code

| File | What |
| --- | --- |
| `modal_app.py` | Image, A10G function, Volumes for weights and results |
| `01_prepare_prompts.py` | Pool of 600 LongBench prompts, trimmed per model |
| `02_capacity.py` | Test 1, all 15 models |
| `03_fill.py` | Test 2, picked models |
| `04_decode_sweep.py` | Test 3, picked models |
| `05_analyze.py` | Tables and plots |
| `prompts.py`, `vllm_log.py`, `sampler.py` | Helpers: trim prompts to a token budget; parse the startup log; record `/metrics` and NVML |
| `tests/` | Trimming and log parsing |

## Cost

Modal's A10 costs $0.000275 per second (about $0.99 an hour), plus a small charge for CPU and memory. Rough GPU time: capacity check about 2 hours (30 starts), fill test about 1 hour, decode sweep about 3 hours. About $6 to $10, under $20 with reruns, against $500 in credits.

## Order

1. Smoke test: Qwen3 1.7B through tests 1 and 2 at small counts, to check the image, the Volume, log parsing and the sampler.
2. Capacity check on all 15; update `models.yaml` notes for any model that fails to load.
3. Fill test and decode sweep on the 6 picked models.
4. Analysis, then the post's tables gain a measured column.

## Open questions

- Does vLLM free tokens that leave a sliding window, and does it let Gemma 4's later layers share the earlier layers' cache?
- How much do the hybrid models' padded pages add per chat?
- Do LFM3's convolution and Qwen3.5's linear-attention kernels keep up with plain attention in decode?
- Is it worth asking Modal support to enable GPU profiling?
