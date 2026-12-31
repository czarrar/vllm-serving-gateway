# Results: KV cache, predicted vs measured

Run 2026-12-30 on Modal (`A10`, full NVIDIA A10 24 GB), vLLM 0.36.0. Methods are in [`PLAN.md`](PLAN.md); the changes from that plan are listed at the end. Every number here comes from `results/*.csv` or the vLLM logs under `results/runs/`. The full tables are in [`results/summary.md`](results/summary.md), made by `05_analyze.py`.

## Short answer

- **Models where every layer keeps its whole cache:** the post's math is exact. vLLM's cache per 8K chat matched it to within 1% for all 9 of them, and the two that ran the fill test (Qwen3 1.7B, MiniCPM5 2B) held exactly the predicted number of chats.
- **Models with windows, shared layers or linear attention:** vLLM's startup report gives each chat 1.15 to 2.1 times the post's cache, so it promises fewer chats. While chats actually run, they use less than that report says: Gemma 4 E2B used 1.03 times the post's number, Qwen3.5 2B 1.11, Olmo 3 7B about 1.27 and LFM3 1.65.
- **Decode speed follows bytes read.** Each step reads the weights plus the cache in use at about 65 to 85% of the A10's 600 GB/s. At 16 long chats, the two hybrid models produce 1.8 to 1.9 times the tokens per second of Qwen3 1.7B, because each step reads about a third as much.
- **A ceiling that has nothing to do with memory:** with long prompts, no model ever ran more than 66 chats at once. vLLM reads new prompts at most 2,048 tokens per step, which limits how fast chats can start. Once that limit is hit, every step also reads a prompt chunk, and step time jumps from about 15 ms to 150 to 420 ms.
- **Raising the chunk to 8,192 tokens removes that ceiling.** The cache then fills: Gemma 4 E2B ran 165 chats, LFM3 105 and Qwen3.5 2B all 122, with each running chat holding the same cache as before. Output tokens per second rose 16 to 17% for Qwen3.5 2B and LFM3 at 64 chats and did not change for Gemma 4 E2B.
- **For Gemma 4 E2B, `--kv-sharing-fast-prefill` is the setting that matters.** It lets the 20 layers that reuse earlier layers' cache skip the prompt, which roughly triples prompt reading and gives 2.5 to 2.6 times the output under load with identical outputs. FlashInfer adds 9 to 16% more once its CUDA graphs are capped at 64 batch sizes, which cuts their memory from 3.65 to 0.70 GiB. Moving the per-layer embedding table to CPU memory (an unmerged vLLM patch) adds room, not speed. With all three and FlashInfer's sampler off, all 216 chats run at once at 872 tokens/s with BF16's exact outputs, against 288 for base. Google's mobile int4 checkpoint gets the same room without the patch (885 tokens/s with FlashInfer) and decodes short chats 2.8 times faster, but loses about 3 F1 points on long-prompt questions.

## 1. Capacity: plain attention matches, the rest does not

The post's budget is 20 GiB minus the weights, and `vLLM / post` compares the cache per 8,192-token chat.

| Model | Design | Post MiB per chat | vLLM MiB per chat | vLLM / post | Post chats | vLLM chats, post's budget |
|---|---|---:|---:|---:|---:|---:|
| Qwen3 1.7B | every layer cached, 8 KV heads | 896 | 896.2 | 1.00× | 19 | 19.2 |
| MiniCPM5 2B | every layer cached, 2 KV heads | 336 | 336.0 | 1.00× | 46 | 46.6 |
| Granite 4.2 3B | every layer cached | 640 | 640.3 | 1.00× | 21 | 21.1 |
| SmolLM3 3B | every layer cached | 576 | 576.2 | 1.00× | 25 | 25.4 |
| Llama 3.2 3B | every layer cached | 896 | 896.6 | 1.00× | 16 | 16.0 |
| Ministral 3 3B | every layer cached | 832 | 832.8 | 1.00× | 16 | 16.7 |
| Qwen3 4B | every layer cached | 1,152 | 1,152.8 | 1.00× | 11 | 11.1 |
| Mistral 7B v0.3 | every layer cached | 1,024 | 1,024.0 | 1.00× | 6 | 6.5 |
| Phi-4-mini 3.8B | every layer cached | 1,024 | 1,031.7 | 1.01× | 12 | 12.8 |
| Qwen3.5 2B | linear attention + 6 full layers | 106 | 121.5 | 1.15× | 159 | 139.1 |
| Qwen3.5 4B | linear attention + 8 full layers | 281 | 324.0 | 1.15× | 44 | 38.6 |
| Olmo 3 7B | 4,096-token windows on 3 of 4 layers | 2,560 | 4,113.1 | 1.61× | 2 | 1.6 |
| Gemma 4 E2B | windows + shared cache | 54 | 103.5 | 1.92× | 216 | 112.8 |
| LFM3-1.7B | convolutions, 256-token windows, 6 full layers | 99 | 205.0 | 2.07× | 173 | 83.9 |
| Gemma 4 E4B | windows + shared cache | 148 | 312.9 | 2.11× | 42 | 20.0 |

Qwen3.5's 1.15× is the page padding PLAN.md expected: vLLM pads the linear-attention state so it lines up with the attention pages.

### The post's 20 GiB budget does not always fit

With the cache budget pinned to the post's number, five models ran out of GPU memory while starting: Gemma 4 E2B and E4B, Qwen3.5 2B and 4B, and Phi-4-mini. vLLM still needs working memory and CUDA graphs on top of the weights and the cache. Each one logged its cache size before failing, so its per-chat number above is still measured. For the fill and decode tests, the two of them in the picked six (Gemma 4 E2B, Qwen3.5 2B) used vLLM's own budget (0.9 of GPU memory), which leaves 0.9 to 2.4 GiB less cache than the post's budget. Qwen3 1.7B, for example, gets 15.43 GiB instead of 16.8, or 17.6 chats instead of 19.2.

## 2. While running, windowed and hybrid models use less than vLLM reports

vLLM's startup number assumes the worst case for each chat. The fill test sends every long prompt at once and samples cache use every second. Peak cache use times cache size, divided by the chats running, gives what each running chat actually held (its prompt plus part of its answer).

| Model | Post MiB per chat | vLLM startup | While running | Running vs post |
|---|---:|---:|---:|---:|
| Qwen3 1.7B | 896 | 896 | 895 | 1.00× |
| MiniCPM5 2B | 336 | 336 | 333 | 0.99× |
| Gemma 4 E2B | 54 | 103.5 | 55 | 1.03× |
| Qwen3.5 2B | 106 | 121.5 | 118 | 1.11× |
| Olmo 3 7B | 2,560 | 4,113 | 3,237 to 3,269 | 1.26 to 1.28× |
| LFM3-1.7B | 99 | 205 | 163 | 1.65× |

- **Gemma 4 E2B behaves as the post says** once it runs: windowed layers free old tokens and later layers reuse the earlier layers' cache. The startup report just doesn't count those savings.
- **Olmo 3 7B shows that the startup number is not a hard limit.** vLLM said 1.6 chats fit, yet 2 full 8K chats ran together at 100% cache use with no pauses. Olmo's peak may come from the moment a prompt is being read, when windowed layers briefly hold the window plus the chunk being read; I did not check this.
- **LFM3 stays 1.65× over the post** even while running. I have not found why.

For Gemma 4 E2B, Qwen3.5 2B and LFM3 these numbers come from 66 running chats with the cache 40 to 63% full (section 3 explains why). The rerun with 8,192-token chunks filled the cache to 99 to 100% and gave the same numbers: 55, 115 to 121 and 163 MiB per running chat. So LFM3's 1.65× is not an artifact of a part-full cache.

## 3. The 66-chat ceiling comes from reading prompts

For Gemma 4 E2B, LFM3 and Qwen3.5 2B, the fill test and the largest long-prompt decode points never had more than 66 chats running, though vLLM had room for 83 to 122. Nothing was paused and the cache was 40 to 63% full.

vLLM works in steps. Each step adds one token to every running chat and reads at most 2,048 tokens of new prompts. An 8K prompt therefore takes 4 steps to read, so at most one new chat starts every 4 steps. Each chat then needs 256 steps to write its answer. By the time about 65 chats have started, the first ones finish, and from then on chats start and finish at the same rate.

The logs show this directly:

- **Gemma 4 E2B, 216 chats sent:** running chats rose steadily by about 1.2 per second for about 50 seconds, reached 65, then stayed at 65 or 66 for over two minutes while the waiting queue drained from 151 to 0, with the cache at 38 to 40% (`results/runs/20261230-142107-fill-gemma-4-e2b-profiled/fill-216/vllm_metrics.csv`).
- **Qwen3.5 2B, long prompts at 64 and 122 chats:** vLLM's own stats line reads about 11,900 prompt tokens/s and 377.6 generated tokens/s with 65 chats running. That is 5.8 steps per second, or about 2,050 prompt tokens per step: every step reads a full 2,048-token chunk (`results/runs/20261230-142938-decode-qwen3-5-2b-profiled/vllm.log`).

The limit depends on output length, not only on memory: with 256-token answers and 8K prompts it sits near 65 chats.

### Rerun with 8,192-token chunks

I reran the fill test and the long-prompt decode points (16, 64 and the startup maximum) for these three models with `--max-num-batched-tokens 8192`, so a whole 8K prompt is read in one step. Results are in `results/fill_b8192.csv` and `results/decode_b8192.csv`.

**The cache now fills.** Fill test, all long prompts sent at once:

| Model | Chats sent | Peak running, 2,048 chunk | Peak running, 8,192 chunk | Peak cache use, 8,192 | MiB per running chat, 8,192 | Pauses |
|---|---:|---:|---:|---:|---:|---:|
| Gemma 4 E2B | 216 | 66 | 165 | 100% | 55 | 0 |
| LFM3-1.7B | 173 | 66 | 105 | 100% | 163 | 1 |
| Qwen3.5 2B | 122 | 66 | 122 | 99% | 121 | 0 |
| Qwen3.5 2B | 159 | 66 | 129 | 100% | 115 | 7 |

Gemma 4 E2B's 165 chats in 8.92 GiB is 2.6 times what vLLM's startup report said would fit. Sending more than fits now causes pauses (Qwen3.5 2B at 159, LFM3 at 173), which never happened at the default chunk because chats could not start fast enough to fill the cache.

**vLLM's startup estimate gets worse for windowed models.** With the bigger chunk, Gemma 4 E2B's reported cache went from 733,005 to 514,132 tokens (89.5 to 62.8 chats of 8K), and LFM3's from 687,453 to 581,146 (83.9 to 70.9). Qwen3.5 2B, which has no windows, did not change (1,003,975 tokens, 122.6 chats). This fits the startup math reserving room for each window plus the chunk being read. The chats that actually ran held the same cache as before, so the lower estimate is pessimism, not a real cost. One side effect: the decode "max" point is set from that estimate, so Gemma 4 E2B's max point dropped to 62 chats, below the 165 that fit.

**Speed: the median step gets much faster, the slow steps get slower.** Long prompts:

| Model | Chats | Median ITL ms, 2,048 → 8,192 | p99 ITL ms, 2,048 → 8,192 | Median TPOT ms, 2,048 → 8,192 | Output tok/s, 2,048 → 8,192 |
|---|---:|---|---|---|---|
| Qwen3.5 2B | 64 | 164.2 → 28.9 | 172.0 → 492.7 | 155.5 → 132.5 | 393 → 456 |
| Qwen3.5 2B | 122 | 168.0 → 46.9 | 174.3 → 541.5 | 168.4 → 264.4 | 384 → 447 |
| LFM3-1.7B | 64 | 156.1 → 23.9 | 163.9 → 475.9 | 147.8 → 124.7 | 413 → 483 |
| Gemma 4 E2B | 64 → 62 | 203.9 → 32.2 | 267.4 → 820.8 | 207.7 → 206.3 | 289 → 282 |

ITL is the time between tokens; TPOT is a chat's average time per token after its first. With the bigger chunk, most steps read no prompt and are fast, but a step that reads a whole 8K prompt takes 430 to 820 ms. Averaged over a chat (TPOT), the gain is small. Throughput rose 16 to 17% for Qwen3.5 2B and LFM3 at 64 chats; Gemma 4 E2B did not gain. Qwen3.5 2B at 122 chats went from 384 to 447 tok/s, and its median time to first token fell from 39,325 to 2,163 ms because chats no longer queue behind the prompt limit (its TPOT rose because 122 chats now run instead of 66). At 16 chats, time to first token roughly doubled (Gemma 4 E2B 1,474 → 3,820 ms), since each step carries more prompt.

vLLM's stats lines show the reading rate behind this: peaks of about 18,000 to 19,000 prompt tokens/s for Qwen3.5 2B and LFM3, against about 11,900 at the default chunk, while Gemma 4 E2B peaks near 10,300. Gemma 4 E2B runs every layer on vLLM's Triton attention kernel (its log: "heterogeneous head dimensions ... forcing TRITON_ATTN backend"), which may explain why it reads prompts slower and gains nothing; I did not test this.

## 4. Decode speed follows bytes read

Below the prompt-reading limit, time between tokens tracks the bytes each step reads: the weights plus the cache in use. Long prompts, 16 chats at once:

| Model | GiB read per step | Median time between tokens | Calculated GB/s | Of 600 GB/s | Output tok/s |
|---|---:|---:|---:|---:|---:|
| Qwen3 1.7B | 17.23 | 38.6 ms | 480 | 80% | 216 |
| MiniCPM5 2B | 9.94 | 23.5 ms | 455 | 76% | 204 |
| Gemma 4 E2B | 9.72 | 17.5 ms | 598 | 100% | 248 |
| Qwen3.5 2B | 5.46 | 13.9 ms | 422 | 70% | 390 |
| LFM3-1.7B | 5.93 | 12.6 ms | 504 | 84% | 411 |

- Qwen3.5 2B and LFM3 read about a third of Qwen3 1.7B's bytes per step and make 1.8 to 1.9 times its tokens per second. Their convolution and linear-attention kernels keep up with plain attention.
- PLAN.md predicted that with a full cache, every model would read about 20 GiB per step, at 60 to 80% of peak bandwidth. Qwen3 1.7B at its full 19 long chats read 19.83 GiB in 51.7 ms (69%); at 153 short chats, 19.94 GiB in 47.4 ms (75%).
- **Gemma 4 E2B calculates above 100%** (up to 134% with one chat), so it doesn't read all of its 8.85 GiB of weights each step. PLAN.md expected this: its per-layer embedding tables are looked up row by row.
- With one chat, the other five models land at 66 to 87% of peak (Olmo 3 7B, the largest, is highest).

Output tokens per second is lower than chats divided by time between tokens because some steps also read new prompts; those slower steps show up in the p99 and in time per output token.

## 5. When every step reads a prompt, prompt reading sets the speed

Past about half the prompt-reading limit, most steps carry a 2,048-token prompt chunk, and median time between tokens jumps:

| Model | Long prompts, 16 chats | Long prompts, 64 chats |
|---|---:|---:|
| Qwen3.5 2B | 13.9 ms | 164.2 ms |
| LFM3-1.7B | 12.6 ms | 156.1 ms |
| Gemma 4 E2B | 17.5 ms | 203.9 ms |

Output tokens per second barely rises from 16 to 64 chats (Qwen3.5 2B: 390 to 393), so the extra cache room buys almost nothing under steady load at these settings. Calculated bandwidth falls to 10 to 18%, most likely because the GPU spends those steps computing on prompts rather than reading memory. Short prompts show the same jump at 373 to 512 chats; for Qwen3.5 2B at 512, vLLM's log shows about 7,100 to 9,400 prompt tokens/s once it is full.

**MiniCPM5 2B got slower overall at its 46-chat maximum** (160 tok/s against 204 at 16 chats). At 46 chats nearly every step reads a prompt chunk, and MiniCPM5 reads prompts slowly: its log shows about 4,760 prompt tokens/s and 107 generated tokens/s with 45 to 46 running, about 420 ms per step. Qwen3.5 2B reads prompts at about 11,900 tokens/s in the same state. I have not checked why MiniCPM5's prompt reading is that much slower.

## 6. Gemma 4 E2B: fast prefill, embedding offload, FlashInfer, quantized checkpoints

`06_gemma_arms.py` starts one server per option, all with 8,192-token chunks and vLLM's own budget (0.9). Each server runs 8 long prompts at 8 at once (outputs kept, to compare with base), the fill test (216 long prompts at once), then long prompts at 16, 64 and 160 at once. Rows are in `results/gemma_arms.csv`.

- **base:** vLLM 0.36 as in sections 1 to 5.
- **fast-prefill:** `--kv-sharing-fast-prefill`. Gemma 4 E2B's last 20 of 35 layers reuse an earlier layer's cache, so they do not need to process prompt tokens; this flag lets them skip them.
- **ple-offload:** `--cpu-offload-gb 5 --cpu-offload-params embed_tokens_per_layer` on a vLLM patched with PR 62354 (not merged; `patches/gemma4-ple-offload-pr62354.patch`). Without the patch the flag does nothing, because the per-layer embedding table is built outside the code the offloader looks at.
- **ple-offload+fast-prefill:** both of the above on the patched image.
- **flashinfer** and **flashinfer+fast-prefill:** `--attention-backend FLASHINFER` on a CUDA 13.0 development image (`nvidia/cuda:13.0.3-devel-ubuntu24.04`, matching torch 2.14.0+cu130) with FlashInfer's prebuilt A10 kernels. The prebuilt set lacks prompt reading for Gemma 4's 512-wide heads, so FlashInfer compiles that one kernel at startup; the image needs the CUDA compiler for it.

**What each server reported at startup:**

| Option | Attention kernel | Weights on GPU | Cache | vLLM says fit (8K) |
|---|---|---:|---:|---:|
| base | Triton, 35 layers | 8.95 GiB | 8.92 GiB | 62.8 |
| fast-prefill | Triton, 35 layers | 9.11 GiB | 8.75 GiB | 61.6 |
| ple-offload | Triton, 35 layers | 4.58 GiB | 13.28 GiB | 93.4 |
| ple-offload+fast-prefill | Triton, 35 layers | 4.74 GiB | 13.11 GiB | 92.3 |
| flashinfer | FlashInfer, 35 layers | 8.95 GiB | 5.53 GiB | 38.9 |
| flashinfer+fast-prefill | FlashInfer, 35 layers | 9.11 GiB | 4.37 GiB | 30.8 |

**Outputs:** for the 8 check prompts (greedy, 256 tokens), every option produced text identical to base, 8 of 8.

**Under load, long prompts:**

| Point | Option | Peak running | Peak cache use | Median TTFT ms | Median ITL ms | p99 ITL ms | Median TPOT ms | Output tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 16 at once | base | 16 | 11% | 3,282 | 17.5 | 820.9 | 53.9 | 240 |
| | fast-prefill | 16 | 11% | 1,008 | 17.4 | 252.2 | 28.1 | 498 |
| | ple-offload | 16 | 7% | 3,255 | 17.5 | 815.7 | 53.6 | 241 |
| | ple-offload+fast-prefill | 16 | 7% | 1,022 | 17.4 | 256.1 | 28.2 | 495 |
| | flashinfer | 16 | 18% | 2,609 | 17.5 | 652.8 | 46.2 | 284 |
| | flashinfer+fast-prefill | 16 | 23% | 832 | 17.5 | 208.3 | 26.2 | 542 |
| 64 at once | base | 64 | 40% | 2,488 | 33.1 | 840.7 | 217.4 | 277 |
| | fast-prefill | 64 | 41% | 797 | 32.9 | 267.4 | 86.1 | 700 |
| | ple-offload | 64 | 27% | 2,463 | 33.0 | 831.5 | 215.7 | 279 |
| | ple-offload+fast-prefill | 64 | 27% | 804 | 32.8 | 270.3 | 86.8 | 694 |
| | flashinfer | 64 | 64% | 1,987 | 31.8 | 670.0 | 177.4 | 339 |
| | flashinfer+fast-prefill | 64 | 82% | 663 | 31.8 | 221.9 | 74.9 | 805 |
| 160 at once | base | 160 | 97% | 3,467 | 827.3 | 870.1 | 541.5 | 285 |
| | fast-prefill | 160 | 99% | 1,395 | 260.9 | 303.1 | 200.8 | 756 |
| | ple-offload | 160 | 65% | 3,443 | 820.4 | 861.8 | 536.8 | 288 |
| | ple-offload+fast-prefill | 160 | 66% | 1,213 | 262.0 | 303.3 | 202.3 | 753 |
| | flashinfer | 102 | 100% | 49,393 | 43.7 | 684.9 | 283.0 | 344 |
| | flashinfer+fast-prefill | 80 | 100% | 26,752 | 40.9 | 231.3 | 95.7 | 798 |
| 216 sent at once | base | 165 | 100% | 86,767 | 63.8 | 859.4 | 389.3 | 288 |
| | fast-prefill | 162 | 100% | 27,924 | 62.5 | 293.4 | 154.7 | 752 |
| | ple-offload | 216 | 88% | 86,705 | 77.1 | 861.9 | 389.8 | 292 |
| | ple-offload+fast-prefill | 216 | 89% | 28,319 | 76.4 | 309.7 | 161.0 | 762 |
| | flashinfer | 102 | 100% | 75,716 | 43.4 | 678.4 | 269.0 | 347 |
| | flashinfer+fast-prefill | 80 | 99% | 30,352 | 40.3 | 229.4 | 91.9 | 802 |

- **Fast prefill:** 2.5 to 2.6 times the output at 64 to 216 chats and about 2.1 times at 16. A step that reads an 8K prompt drops from about 0.82 to 0.86 s (p99 ITL) to 0.25 to 0.30 s, and median time to first token falls about 3 times. vLLM's stats lines show prompt reading peaking near 32,500 tokens/s against about 11,100 for base. The median gap between tokens does not change, so steps that read no prompt cost the same; the gain is all in prompt reading. Cache per chat is unchanged.
- **Embedding offload:** the table leaves the GPU (8.95 to 4.58 GiB of weights) and the cache grows from 8.92 to 13.28 GiB, so all 216 chats of the post's estimate now run at once at 88% cache use, about 56 MiB per chat. Speed is unchanged at every point (about 1% either way), so reading the table from CPU memory costs nothing measurable here. It buys room, not speed: under this load Gemma 4 E2B is limited by prompt reading.
- **Both together:** the gains add up. Speed matches fast-prefill alone (within 1% at every point), and the cache matches the offload alone (13.11 GiB), so all 216 chats run at once at 762 tokens/s, against 288 for base with 165 running. This was the best setting in the first round; 6.3 improves on it. The offload still needs the unmerged patch.
- **FlashInfer reads prompts faster but leaves less room.** The logs confirm FlashInfer on all 35 layers. Where the number of running chats is the same (16 and 64 at once), it gives 18 to 22% more output than Triton alone (240 to 284, 277 to 339 tokens/s) and 9 to 15% more on top of fast prefill (498 to 542, 700 to 805), because a step that reads a prompt is shorter (p99 ITL about 0.65 s against 0.82 s, and 0.21 against 0.25 with fast prefill). The cost is memory: vLLM's CUDA graph capture took 2.95 GiB with FlashInfer and 3.95 GiB with FlashInfer plus fast prefill, against 0.46 and 0.47 GiB with Triton, so the cache shrinks to 5.53 and 4.37 GiB. At 160 and 216 chats only 102 and 80 run at once and the rest wait (median time to first token 27 to 76 s). The lower median ITL at those points comes from fewer chats running, not faster kernels. Capturing fewer batch sizes fixes this (6.1). Startup also takes longer (101 to 127 s against 81 to 105 s), mostly the one-time kernel compile during graph capture.

### 6.1 FlashInfer's CUDA graph memory comes from the number of captured batch sizes

By default vLLM 0.36 captures CUDA graphs for every batch size from 1 to 512 (51 sizes). With FlashInfer each captured size takes about 0.07 GiB of graph pool, against about 0.007 GiB with Triton (0.36 GiB for all 51), so capping the sizes gives the cache back. Batches above the largest captured size run without a full CUDA graph. All rows: FlashInfer + fast prefill on the FlashInfer image; outputs 8 of 8 identical to base for every row.

| Option | Captured sizes | Graph pool | Cache | vLLM says fit (8K) | 64 at once, tok/s | 160 at once: running, tok/s |
|---|---|---:|---:|---:|---:|---:|
| uncapped (flashinfer+fast-prefill) | 1 to 512 | 3.65 GiB | 4.37 GiB | 30.8 | 805 | 80, 798 |
| `--max-cudagraph-capture-size 256` | 1 to 256 | 2.50 GiB | 5.63 GiB | 39.6 | 809 | not run |
| `--max-cudagraph-capture-size 128` | 1 to 128 | 1.30 GiB | 6.90 GiB | 48.5 | 814 | not run |
| `--max-cudagraph-capture-size 64` | 1 to 64 (11) | 0.70 GiB | 7.51 GiB | 52.8 | 812 | 139, 876 |
| 10 sizes up to 128 (`cudagraph_capture_sizes`) | 1 to 128 (10) | 0.64 GiB | 7.59 GiB | 53.4 | 812 | 140, 875 |
| cap 64 + `cudagraph_mode` FULL_DECODE_ONLY | 1 to 64 | 0.70 GiB | 8.19 GiB | 57.6 | 824 | not run |

- **Capping at 64 costs no speed.** At 16 and 64 at once the capped options with full graphs are within 1% of each other (544 to 548 and 809 to 814 tokens/s). At 160 at once the cap-64 server runs 139 chats (cache at 100%) and makes 876 tokens/s, against 80 chats and 798 uncapped. The per-point numbers show no slowdown when the batch passes the largest captured size; per-step timing was not checked.
- **FULL_DECODE_ONLY** without a cap ran out of memory at startup. With the cap it starts, keeps 0.68 GiB more cache, and was the fastest at 64 at once (824 tokens/s, one run).

### 6.2 FlashInfer's sampler takes another 0.9 GiB

On the FlashInfer image, vLLM also turns on FlashInfer's top-p/top-k sampler, which reserves more memory at startup. Triton with fast prefill on that image had 7.85 GiB of cache against 8.75 on the base image. With `VLLM_USE_FLASHINFER_SAMPLER=0` it is back to 8.75, and FlashInfer cap 64 goes from 7.51 to 8.41 GiB. Speed did not change (cap 64 at 64 at once: 812 and 813 tokens/s; outputs 8 of 8). Every test here decodes greedily, so the cost of vLLM's fallback sampler for top-p/top-k traffic was not measured.

### 6.3 FlashInfer with the embedding offload

A fifth image puts the PR 62354 patch on the FlashInfer image. Weights on GPU drop to 4.74 GiB as with Triton. One server (cap 64 + offload, first run) landed on a 24,564 MiB card, got 13.21 GiB of cache and ran 3 to 8% faster at every point; it was rerun on the normal 23,028 MiB card, and only the rerun is used. Every other run in this section was on a 23,028 MiB card.

| Option (all with fast prefill + offload) | Cache | vLLM says fit (8K) | 64 at once, tok/s | 160 at once: running, tok/s, p99 TTFT s | 216 sent: running, cache use, tok/s, p99 TTFT s |
|---|---:|---:|---:|---|---|
| Triton (ple-offload+fast-prefill) | 13.11 GiB | 92.3 | 694 | 160, 753, 41.9 | 216, 89%, 762, 59.2 |
| FlashInfer cap 64 | 11.87 GiB | 83.5 | 801 | 160, 863, 34.8 | 216, 98%, 881, 49.2 |
| FlashInfer 10 sizes up to 128 | 11.95 GiB | 84.1 | 793 | 160, 854, 35.2 | 216, 97%, 872, 49.9 |
| FlashInfer cap 64, sampler off | 12.77 GiB | 89.8 | 793 | 160, 857, 35.3 | 216, 91%, 872, 49.9 |

- **FlashInfer beats Triton at every point** once both carry the offload: 14 to 16% more output at 64 to 216, and p99 time to first token 2.9 s lower at 64 and 7 to 10 s lower at 160 and 216. Triton keeps 0.3 to 1.2 GiB more cache.
- **The offload against cap 64 alone:** 1% slower at 16 and 64 at once (539 against 544, 801 against 812) but all 216 run at once (against 139). At 160 at once it admits every chat, so median TTFT drops from 6.7 to 1.0 s while median ITL rises from 56 to 215 ms and output falls 1% (863 against 876).
- The three FlashInfer rows are within about 1 to 2% of each other (one run each); the sampler off adds 0.9 GiB.

### 6.4 Google's quantized checkpoints

Google publishes two quantization-aware-trained versions of Gemma 4 E2B in compressed-tensors format: `google/gemma-4-E2B-it-qat-w4a16-ct` (int4 weights, BF16 activations; revision 971342c) and `google/gemma-4-E2B-it-qat-mobile-ct` (int4 weights, an int8 embedding table, and a config that asks for int8 activations; revision 594b1c7). Both use the stock vLLM 0.36 image. From the logs:

- w4a16 runs on Marlin kernels and keeps the per-layer embedding table in BF16.
- Mobile runs on Marlin plus Humming (layers 15 to 34 MLP and the output layer) with a quantized embedding. Both are weight-only kernels, and no log line mentions int8 activations, so on the A10 (sm86) the int8 activations are most likely not applied. This was not checked in vLLM's source.
- Both tokenizers carry 267 extra merges and remap one id (249788), but they produce the same token ids as BF16 on all 1,040 prompts.

**Startup and speed** (BF16 row is a second fast-prefill run; one run per row):

| Option | Weights on GPU | Cache | vLLM says fit (8K) | 1 short chat: TPOT ms | 16 short chats, tok/s | 64 long, tok/s | 160 long: running, tok/s | 216 sent: running, tok/s | Outputs identical to BF16 |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| BF16 fast-prefill | 9.11 GiB | 8.75 GiB | 61.6 | 12.0 | 1,048 | 699 | 160, 756 | 162, 752 | 8 of 8 |
| w4a16 + fast prefill | 7.36 GiB | 10.52 GiB | 74.1 | 6.5 | 1,753 | 724 | not run | not run | 6 of 8 |
| w4a16 + offload + fast prefill | 2.98 GiB | 14.88 GiB | 104.8 | 6.6 | 1,728 | 700 | not run | not run | 7 of 8 |
| mobile + fast prefill | 2.44 GiB | 15.19 GiB | 106.9 | 4.3 | 2,309 | 729 | 160, 745 | 216, 763 | 3 of 8 |
| mobile + FlashInfer cap 64, sampler off | 2.44 GiB | 14.92 GiB | 105.0 | not run | not run | 861 | 160, 871 | 216, 885 | 2 of 8 |

The 160 and 216 numbers for BF16 fast-prefill are from its first run (table above).

- **Short chats get much faster, long ones barely.** One short chat decodes 1.8 times (w4a16) to 2.8 times (mobile) faster, and 16 short chats give 1.7 to 2.2 times the output, because each step reads fewer weight bytes. With long prompts the gain is 3 to 4% at 64 at once, since prompt reading sets the speed there (section 5).
- **Mobile frees the most room:** its weights are 2.44 GiB, so the cache is 15.19 GiB and all 216 chats run at 77% cache use without any patch. On FlashInfer with cap 64 and the sampler off it makes the most output of any option at 64 at once (861 tokens/s) and with all 216 running (885), and 871 at 160 (FlashInfer cap 64 in BF16: 876 with 139 running).
- **w4a16 with the offload** gets almost mobile's room (14.88 GiB) with the per-layer table on CPU, 1 to 3% slower than w4a16 alone.

**Answer quality.** `07_quality.py` asks each option LongBench questions (hotpotqa, musique, 2wikimqa): 440 long prompts and 600 short ones, greedy, 32 answer tokens, and scores LongBench's qa_f1 (×100). The change against BF16 fast-prefill has a paired bootstrap 95% interval. Raw scores are low because answers are cut at 32 tokens with no task prompt; compare the changes. Full table: `results/quality_summary.md`.

| Option | Long: F1 | Long: change [95% CI] | Short: F1 | Short: change [95% CI] |
|---|---:|---|---:|---|
| BF16 fast-prefill | 30.32 | | 17.66 | |
| w4a16 + fast prefill | 27.83 | −2.49 [−5.00, +0.09] | 17.15 | −0.51 [−1.96, +0.94] |
| mobile + fast prefill | 27.00 | −3.33 [−5.77, −0.72] | 17.16 | −0.50 [−1.74, +0.72] |
| mobile + FlashInfer cap 64, sampler off | 27.10 | −3.22 [−5.87, −0.53] | 17.54 | −0.12 [−1.51, +1.24] |

- **Mobile loses about 3 points on long prompts**, and the interval excludes zero. The biggest drop is 2wikimqa (−7.09 [−12.94, −2.36] on Triton, 67 prompts).
- **w4a16 loses about 2.5 points**; the interval just reaches zero.
- **On short prompts neither is measurably worse.**
- w4a16 with the offload was not scored.

### Best overall for Gemma 4 E2B on an A10

All commands add the harness's flags: `--max-model-len 8192 --max-num-seqs 512 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.9 --no-enable-prefix-caching --no-enable-extensible-kv-cache --kv-cache-dtype auto`.

- **Same outputs as BF16, up to about 64 chats:** FlashInfer image, `--attention-backend FLASHINFER --kv-sharing-fast-prefill --max-cudagraph-capture-size 64` with `VLLM_USE_FLASHINFER_SAMPLER=0`. 8.41 GiB cache, 813 tokens/s at 64 at once (run `20261230-232224-...-fi-fp-cap64-nofisampler`, screen suite only; the full suite with the sampler on is `20261230-232218-...-fi-fp-cap64`).
- **Same outputs as BF16, the most chats:** the same flags plus `--cpu-offload-gb 5 --cpu-offload-params embed_tokens_per_layer` on the FlashInfer image with the PR 62354 patch. 12.77 GiB cache, all 216 at once at 872 tokens/s, 857 at 160 (run `20261230-233553-...-fi-fp-cap64-nofisampler-ple-r1`). It needs the unmerged patch.
- **If about 3 F1 points on long prompts is acceptable:** `google/gemma-4-E2B-it-qat-mobile-ct` with the first command's flags. No patch, 14.92 GiB cache, all 216 at once at 885 tokens/s, and short chats decode about 2.8 times faster on Triton (run `20261230-234303-...-mobile-fi-cap64-nofis`).

## Still open

The open questions, with what each would answer and a rough cost, are in [`FOLLOWUPS.md`](FOLLOWUPS.md). The main ones: repeat runs of the winners, the sampler-off cost under top-p/top-k sampling, quality for w4a16 with the offload, multi-token prediction, an arrival-rate sweep, and answer quality across models (sections 1 to 5 measured memory and speed only).

## Changes from PLAN.md

- **GPU:** Modal's `A10` is the full NVIDIA A10 (driver 620.70.10, 23,028 MiB), not AWS's A10G. Both have 24 GB and 600 GB/s.
- **Budgets:** of the five models that ran out of memory with the post's budget, two were in the picked six, Gemma 4 E2B and Qwen3.5 2B. Both used vLLM's own budget (0.9) for the fill and decode tests. The plan allowed this only for Gemma 4 E2B.
- **Mistral models:** the first capacity run failed for Ministral 3 3B and Mistral 7B v0.3 because the weight lookup expected the Mistral-format file we skip on purpose. `modal_app.py` now applies the same skip list when it looks up cached weights, and both models were rerun.
- **`over_capacity`:** a decode point is flagged if any chat was paused, or if fewer chats ever ran at once than the target (or the number of prompts, if smaller). Waiting alone is not flagged.
- **Extra evidence:** sections 3 and 5 use vLLM's own periodic stats lines in `vllm.log` (prompt and generated tokens per second), which the plan did not list.
- **Tables:** `05_analyze.py` writes `results/summary.md`; no plots yet.
- **Gemma 4 E2B options (06):** not in the plan. Two extra Modal images (FlashInfer on a CUDA 13.0 development base with the compiler; the PR 62354 patch applied at build time); `modal_app.py` picks the image from `spec["image"]`, passes extra flags, keeps fixed concurrency levels above vLLM's estimate, and records the attention kernels from the startup log.
- **Gemma 4 E2B round 2 (06, 07):** `06_gemma_arms.py` arms can set a checkpoint and environment variables; each row records a config hash (repo, revision, image, flags, env), a replicate number, the GPU's memory and the graph settings from the log (`vllm_log.graph_settings`), and `--suite` picks the points (full, screen, quant). A fifth image adds the PR 62354 patch to the FlashInfer image. `07_quality.py` (answer quality) is new and was not in the plan.
- **Chunk rerun:** not in the plan, which kept vLLM's default chunk. `03_fill.py` and `04_decode_sweep.py` take `--batched-tokens N`, write separate `_bN` tables, and size the "max" point from that server's own startup log.

## Reproduce

```bash
.venv/bin/modal run 01_prepare_prompts.py
.venv/bin/modal run 02_capacity.py
.venv/bin/modal run 03_fill.py
.venv/bin/modal run 04_decode_sweep.py
.venv/bin/modal run 03_fill.py --models "Gemma 4 E2B,LFM3-1.7B,Qwen3.5 2B" --batched-tokens 8192
.venv/bin/modal run 04_decode_sweep.py --models "Gemma 4 E2B,LFM3-1.7B,Qwen3.5 2B" --levels 16,64,max --lengths long --batched-tokens 8192
.venv/bin/modal run 06_gemma_arms.py --arms base,fast-prefill,flashinfer,flashinfer+fast-prefill,ple-offload,ple-offload+fast-prefill
.venv/bin/modal run 06_gemma_arms.py --arms fi-fp-cap64,fi-fp-sparse128,fi-fp-cap64+ple,fi-fp-sparse128+ple,mobile+fast-prefill,mobile+fi-cap64-nofis --suite full
.venv/bin/modal run 06_gemma_arms.py --arms fi-fp-cap64+ple,fi-fp-cap64-nofisampler+ple --suite full --replicate 1
.venv/bin/modal run 06_gemma_arms.py --arms triton-fp@fi-image,fi-fp-cap128,fi-fp-cap256,fi-fp-decode-only,fi-fp-decode-only-cap64,triton-fp@fi-image-nofisampler,fi-fp-cap64-nofisampler --suite screen
.venv/bin/modal run 06_gemma_arms.py --arms w4a16+fast-prefill,mobile+fast-prefill,w4a16+ple+fast-prefill --suite quant
.venv/bin/modal run 06_gemma_arms.py --arms fast-prefill --suite quant --replicate 1
.venv/bin/modal run 07_quality.py
.venv/bin/modal run 07_quality.py --arms mobile+fi-cap64-nofis
.venv/bin/python 05_analyze.py
```

Cost: $16.01 of Modal usage for December 2026, smoke test, the chunk rerun (about $1.62), the first Gemma options (about $2.60) and round 2 of Gemma options with quality (about $5.0) included, all covered by credits.
