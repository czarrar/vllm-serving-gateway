# Summary tables

Made by `05_analyze.py` from `results/*.csv`. Do not edit by hand.

## Capacity (all 15)

Per-chat cache is the same in both starts; the profiled one is shown. Sorted by vLLM / post.

| Model | Post MiB/chat | vLLM MiB/chat | vLLM / post | Post chats | Chats, post's budget | That start | Chats, vLLM's budget (0.9) | Weights GiB | Cache GiB (0.9) |
|---|---|---|---|---|---|---|---|---|---|
| Granite 4.2 3B | 640 | 640.3 | 1.00× | 21 | 21.1 | ready | 19.1 | 6.85 | 11.93 |
| MiniCPM5 2B | 336 | 336.0 | 1.00× | 46 | 46.6 | ready | 42.2 | 4.69 | 13.85 |
| Mistral 7B v0.3 | 1,024 | 1,024.0 | 1.00× | 6 | 6.5 | ready | 5.6 | 13.51 | 5.59 |
| Qwen3 1.7B | 896 | 896.2 | 1.00× | 19 | 19.2 | ready | 17.6 | 3.22 | 15.43 |
| SmolLM3 3B | 576 | 576.2 | 1.00× | 25 | 25.4 | ready | 22.9 | 5.76 | 12.88 |
| Llama 3.2 3B | 896 | 896.6 | 1.00× | 16 | 16.0 | ready | 14.2 | 6.00 | 12.46 |
| Ministral 3 3B | 832 | 832.8 | 1.00× | 16 | 16.7 | ready | 15.1 | 6.48 | 12.28 |
| Qwen3 4B | 1,152 | 1,152.8 | 1.00× | 11 | 11.1 | ready | 9.8 | 7.56 | 11.01 |
| Phi-4-mini 3.8B | 1,024 | 1,031.7 | 1.01× | 12 | 12.8 | failed | 10.6 | 7.15 | 10.72 |
| Qwen3.5 2B | 106 | 121.5 | 1.15× | 159 | 139.1 | failed | 122.6 | 3.56 | 14.54 |
| Qwen3.5 4B | 281 | 324.0 | 1.15× | 44 | 38.6 | failed | 31.9 | 7.92 | 10.09 |
| Olmo 3 7B | 2,560 | 4,113.1 | 1.61× | 2 | 1.6 | ready | 1.2 | 13.59 | 4.82 |
| Gemma 4 E2B | 54 | 103.5 | 1.92× | 216 | 112.8 | failed | 89.5 | 8.85 | 9.04 |
| LFM3-1.7B | 99 | 205.0 | 2.07× | 173 | 83.9 | ready | 76.9 | 3.36 | 15.40 |
| Gemma 4 E4B | 148 | 312.9 | 2.11× | 42 | 20.0 | failed | 12.1 | 14.17 | 3.70 |

## Fill test

MiB per running chat = peak cache use × cache size / peak running: what each chat held while running, prompt plus part of its answer.

| Model | Budget | Chats sent | vLLM says fit | Peak running | Peak waiting | Peak cache use | MiB per running chat | vs post | Preemptions | All 256 tokens | Median ITL ms | Output tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Gemma 4 E2B | profiled | 89 | 89.5 | 66 | 87 | 40% | 55 | 1.03× | 0 | True | 173.7 | 284 |
| Gemma 4 E2B | profiled | 216 | 89.5 | 66 | 214 | 40% | 55 | 1.03× | 0 | True | 207.7 | 289 |
| LFM3-1.7B | pinned | 83 | 83.9 | 66 | 81 | 63% | 163 | 1.65× | 0 | True | 133.0 | 427 |
| LFM3-1.7B | pinned | 173 | 83.9 | 66 | 170 | 63% | 163 | 1.65× | 0 | True | 158.6 | 410 |
| MiniCPM5 2B | pinned | 46 | 46.6 | 46 | 44 | 98% | 333 | 0.99× | 0 | True | 46.4 | 190 |
| Olmo 3 7B | pinned | 1 | 1.6 | 1 | 0 | 49% | 3,237 | 1.26× | 0 | True | 36.0 | 23 |
| Olmo 3 7B | pinned | 2 | 1.6 | 2 | 1 | 100% | 3,269 | 1.28× | 0 | True | 42.0 | 35 |
| Qwen3 1.7B | pinned | 19 | 19.2 | 19 | 16 | 99% | 895 | 1.00× | 0 | True | 51.0 | 213 |
| Qwen3.5 2B | profiled | 122 | 122.6 | 66 | 118 | 52% | 118 | 1.11× | 0 | True | 160.0 | 403 |
| Qwen3.5 2B | profiled | 159 | 122.6 | 66 | 156 | 52% | 118 | 1.11× | 0 | True | 164.0 | 395 |

## Decode sweep

ITL = time between tokens; TPOT = time per output token after the first.

| Model | Prompts | Concurrency | Peak running | Median TTFT ms | Median ITL ms | p99 ITL ms | Median TPOT ms | Output tok/s | Over capacity |
|---|---|---|---|---|---|---|---|---|---|
| Gemma 4 E2B | short | 1 | 1 | 60 | 11.8 | 15.4 | 11.9 | 81 |  |
| Gemma 4 E2B | short | 4 | 4 | 194 | 12.6 | 16.7 | 12.9 | 294 |  |
| Gemma 4 E2B | short | 16 | 16 | 410 | 14.1 | 121.7 | 15.7 | 919 |  |
| Gemma 4 E2B | short | 64 | 64 | 583 | 19.8 | 146.7 | 30.2 | 1,966 |  |
| Gemma 4 E2B | short | 512 | 512 | 3,762 | 172.5 | 181.7 | 157.2 | 2,852 |  |
| Gemma 4 E2B | long | 1 | 1 | 801 | 12.4 | 13.0 | 12.5 | 64 |  |
| Gemma 4 E2B | long | 4 | 4 | 1,447 | 13.6 | 219.6 | 19.8 | 157 |  |
| Gemma 4 E2B | long | 16 | 16 | 1,474 | 17.5 | 245.0 | 57.8 | 248 |  |
| Gemma 4 E2B | long | 64 | 64 | 1,860 | 203.9 | 267.4 | 207.7 | 289 |  |
| Gemma 4 E2B | long | 89 | 66 | 22,152 | 210.0 | 255.6 | 217.8 | 290 | yes |
| LFM3-1.7B | short | 1 | 1 | 41 | 8.8 | 9.4 | 8.8 | 112 |  |
| LFM3-1.7B | short | 4 | 4 | 122 | 9.0 | 9.7 | 9.1 | 405 |  |
| LFM3-1.7B | short | 16 | 16 | 291 | 9.7 | 85.6 | 10.9 | 1,325 |  |
| LFM3-1.7B | short | 64 | 64 | 421 | 12.6 | 107.3 | 20.4 | 2,903 |  |
| LFM3-1.7B | short | 512 | 512 | 3,357 | 158.2 | 173.2 | 143.5 | 3,216 |  |
| LFM3-1.7B | long | 1 | 1 | 435 | 9.0 | 9.7 | 9.1 | 93 |  |
| LFM3-1.7B | long | 4 | 4 | 822 | 9.8 | 110.5 | 12.9 | 248 |  |
| LFM3-1.7B | long | 16 | 16 | 826 | 12.6 | 122.0 | 35.3 | 411 |  |
| LFM3-1.7B | long | 64 | 64 | 1,422 | 156.1 | 163.9 | 147.8 | 413 |  |
| LFM3-1.7B | long | 83 | 66 | 12,360 | 159.0 | 165.5 | 160.1 | 408 | yes |
| MiniCPM5 2B | short | 1 | 1 | 57 | 12.3 | 13.5 | 12.3 | 80 |  |
| MiniCPM5 2B | short | 4 | 4 | 178 | 12.2 | 13.6 | 12.4 | 306 |  |
| MiniCPM5 2B | short | 16 | 16 | 414 | 13.5 | 120.8 | 15.1 | 951 |  |
| MiniCPM5 2B | short | 64 | 64 | 682 | 19.7 | 174.1 | 32.3 | 1,847 |  |
| MiniCPM5 2B | short | 373 | 373 | 3,997 | 248.9 | 378.1 | 231.4 | 1,545 |  |
| MiniCPM5 2B | long | 1 | 1 | 736 | 13.1 | 13.8 | 13.1 | 63 |  |
| MiniCPM5 2B | long | 4 | 4 | 1,388 | 15.0 | 209.2 | 21.1 | 151 |  |
| MiniCPM5 2B | long | 16 | 16 | 1,791 | 23.5 | 282.0 | 72.2 | 204 |  |
| MiniCPM5 2B | long | 46 | 46 | 3,258 | 366.9 | 439.1 | 284.4 | 160 |  |
| Olmo 3 7B | short | 1 | 1 | 165 | 31.0 | 31.8 | 31.0 | 32 |  |
| Olmo 3 7B | short | 4 | 4 | 507 | 35.4 | 36.8 | 35.9 | 106 |  |
| Olmo 3 7B | short | 12 | 12 | 1,048 | 44.0 | 187.9 | 46.7 | 236 |  |
| Olmo 3 7B | long | 1 | 1 | 1,814 | 36.0 | 37.6 | 36.0 | 23 |  |
| Qwen3 1.7B | short | 1 | 1 | 43 | 9.1 | 9.7 | 9.1 | 109 |  |
| Qwen3 1.7B | short | 4 | 4 | 130 | 9.8 | 11.6 | 10.0 | 383 |  |
| Qwen3 1.7B | short | 16 | 16 | 300 | 12.4 | 88.6 | 13.5 | 1,085 |  |
| Qwen3 1.7B | short | 64 | 64 | 491 | 24.6 | 125.4 | 32.7 | 1,854 |  |
| Qwen3 1.7B | short | 153 | 153 | 755 | 47.4 | 168.6 | 71.4 | 2,047 |  |
| Qwen3 1.7B | long | 1 | 1 | 535 | 11.0 | 11.5 | 11.0 | 77 |  |
| Qwen3 1.7B | long | 4 | 4 | 991 | 16.5 | 148.4 | 20.6 | 164 |  |
| Qwen3 1.7B | long | 16 | 16 | 1,107 | 38.6 | 197.2 | 69.0 | 216 |  |
| Qwen3 1.7B | long | 19 | 19 | 1,337 | 51.7 | 210.0 | 87.8 | 204 |  |
| Qwen3.5 2B | short | 1 | 1 | 46 | 9.3 | 9.9 | 9.3 | 104 |  |
| Qwen3.5 2B | short | 4 | 4 | 133 | 9.6 | 10.7 | 9.7 | 392 |  |
| Qwen3.5 2B | short | 16 | 16 | 310 | 11.0 | 76.9 | 12.2 | 1,192 |  |
| Qwen3.5 2B | short | 64 | 64 | 456 | 17.7 | 116.0 | 25.8 | 2,328 |  |
| Qwen3.5 2B | short | 512 | 441 | 7,899 | 176.0 | 188.8 | 149.9 | 2,715 | yes |
| Qwen3.5 2B | long | 1 | 1 | 447 | 9.7 | 10.1 | 9.7 | 88 |  |
| Qwen3.5 2B | long | 4 | 4 | 882 | 10.3 | 115.1 | 13.5 | 236 |  |
| Qwen3.5 2B | long | 16 | 16 | 979 | 13.9 | 126.8 | 36.7 | 390 |  |
| Qwen3.5 2B | long | 64 | 64 | 1,494 | 164.2 | 172.0 | 155.5 | 393 |  |
| Qwen3.5 2B | long | 122 | 66 | 39,325 | 168.0 | 174.3 | 168.4 | 384 | yes |

## Calculated bandwidth

Weights plus the cache in use at peak, divided by median time between tokens. Above 1 chat, many steps also read new prompts, so this understates decode-only bandwidth.

| Model | Prompts | Concurrency | GiB read per step | Median ITL ms | GB/s | Of 600 GB/s | Over capacity |
|---|---|---|---|---|---|---|---|
| Gemma 4 E2B | short | 1 | 8.86 | 11.8 | 805 | 134% |  |
| Gemma 4 E2B | short | 4 | 8.90 | 12.6 | 758 | 126% |  |
| Gemma 4 E2B | short | 16 | 9.06 | 14.1 | 689 | 115% |  |
| Gemma 4 E2B | short | 64 | 9.69 | 19.8 | 525 | 88% |  |
| Gemma 4 E2B | short | 512 | 15.36 | 172.5 | 96 | 16% |  |
| Gemma 4 E2B | long | 1 | 8.95 | 12.4 | 772 | 129% |  |
| Gemma 4 E2B | long | 4 | 9.10 | 13.6 | 718 | 120% |  |
| Gemma 4 E2B | long | 16 | 9.72 | 17.5 | 598 | 100% |  |
| Gemma 4 E2B | long | 64 | 12.32 | 203.9 | 65 | 11% |  |
| Gemma 4 E2B | long | 89 | 12.42 | 210.0 | 64 | 11% | yes |
| LFM3-1.7B | short | 1 | 3.38 | 8.8 | 413 | 69% |  |
| LFM3-1.7B | short | 4 | 3.46 | 9.0 | 413 | 69% |  |
| LFM3-1.7B | short | 16 | 3.73 | 9.7 | 411 | 68% |  |
| LFM3-1.7B | short | 64 | 4.92 | 12.6 | 420 | 70% |  |
| LFM3-1.7B | short | 512 | 15.03 | 158.2 | 102 | 17% |  |
| LFM3-1.7B | long | 1 | 3.55 | 9.0 | 422 | 70% |  |
| LFM3-1.7B | long | 4 | 4.00 | 9.8 | 440 | 73% |  |
| LFM3-1.7B | long | 16 | 5.93 | 12.6 | 504 | 84% |  |
| LFM3-1.7B | long | 64 | 13.57 | 156.1 | 93 | 16% |  |
| LFM3-1.7B | long | 83 | 13.88 | 159.0 | 94 | 16% | yes |
| MiniCPM5 2B | short | 1 | 4.73 | 12.3 | 414 | 69% |  |
| MiniCPM5 2B | short | 4 | 4.85 | 12.2 | 426 | 71% |  |
| MiniCPM5 2B | short | 16 | 5.35 | 13.5 | 425 | 71% |  |
| MiniCPM5 2B | short | 64 | 7.32 | 19.7 | 398 | 66% |  |
| MiniCPM5 2B | short | 373 | 19.14 | 248.9 | 83 | 14% |  |
| MiniCPM5 2B | long | 1 | 5.02 | 13.1 | 413 | 69% |  |
| MiniCPM5 2B | long | 4 | 6.00 | 15.0 | 429 | 71% |  |
| MiniCPM5 2B | long | 16 | 9.94 | 23.5 | 455 | 76% |  |
| MiniCPM5 2B | long | 46 | 19.67 | 366.9 | 58 | 10% |  |
| Olmo 3 7B | short | 1 | 14.09 | 31.0 | 488 | 81% |  |
| Olmo 3 7B | short | 4 | 15.59 | 35.4 | 474 | 79% |  |
| Olmo 3 7B | short | 12 | 19.60 | 44.0 | 478 | 80% |  |
| Olmo 3 7B | long | 1 | 17.47 | 36.0 | 521 | 87% |  |
| Qwen3 1.7B | short | 1 | 3.33 | 9.1 | 394 | 66% |  |
| Qwen3 1.7B | short | 4 | 3.66 | 9.8 | 400 | 67% |  |
| Qwen3 1.7B | short | 16 | 4.97 | 12.4 | 431 | 72% |  |
| Qwen3 1.7B | short | 64 | 10.22 | 24.6 | 446 | 74% |  |
| Qwen3 1.7B | short | 153 | 19.94 | 47.4 | 452 | 75% |  |
| Qwen3 1.7B | long | 1 | 4.10 | 11.0 | 401 | 67% |  |
| Qwen3 1.7B | long | 4 | 6.72 | 16.5 | 439 | 73% |  |
| Qwen3 1.7B | long | 16 | 17.23 | 38.6 | 480 | 80% |  |
| Qwen3 1.7B | long | 19 | 19.83 | 51.7 | 411 | 69% |  |
| Qwen3.5 2B | short | 1 | 3.59 | 9.3 | 413 | 69% |  |
| Qwen3.5 2B | short | 4 | 3.69 | 9.6 | 415 | 69% |  |
| Qwen3.5 2B | short | 16 | 4.09 | 11.0 | 400 | 67% |  |
| Qwen3.5 2B | short | 64 | 5.67 | 17.7 | 344 | 57% |  |
| Qwen3.5 2B | short | 512 | 18.10 | 176.0 | 110 | 18% | yes |
| Qwen3.5 2B | long | 1 | 3.68 | 9.7 | 409 | 68% |  |
| Qwen3.5 2B | long | 4 | 4.03 | 10.3 | 419 | 70% |  |
| Qwen3.5 2B | long | 16 | 5.46 | 13.9 | 422 | 70% |  |
| Qwen3.5 2B | long | 64 | 10.93 | 164.2 | 71 | 12% |  |
| Qwen3.5 2B | long | 122 | 11.16 | 168.0 | 71 | 12% | yes |

## Prompt chunk: default vs larger

vLLM reads at most 2,048 prompt tokens per step by default; the rerun rows raise that with --max-num-batched-tokens. Their "vLLM says fit" and cache GiB come from each rerun server's own startup log. MiB per running chat = peak cache use × cache GiB × 1,024 / peak running.

### Fill test (fill_b8192)

| Model | Prompt chunk | Chats sent | vLLM says fit | Peak running | Peak waiting | Peak cache use | Cache GiB | MiB per running chat | Preemptions | All 256 tokens | Median ITL ms | Output tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Gemma 4 E2B | 8,192 | 62 | 62.8 | 62 | 58 | 38% | 8.92 | 56 | 0 | True | 32.0 | 279 |
| Gemma 4 E2B | 2,048 (default) | 89 | 89.5 | 66 | 87 | 40% | 9.04 | 55 | 0 | True | 173.7 | 284 |
| Gemma 4 E2B | 2,048 (default) | 216 | 89.5 | 66 | 214 | 40% | 9.04 | 55 | 0 | True | 207.7 | 289 |
| Gemma 4 E2B | 8,192 | 216 | 62.8 | 165 | 213 | 100% | 8.92 | 55 | 0 | True | 63.0 | 288 |
| LFM3-1.7B | 8,192 | 70 | 70.9 | 70 | 66 | 67% | 16.80 | 164 | 0 | True | 26.7 | 482 |
| LFM3-1.7B | 2,048 (default) | 83 | 83.9 | 66 | 81 | 63% | 16.80 | 163 | 0 | True | 133.0 | 427 |
| LFM3-1.7B | 2,048 (default) | 173 | 83.9 | 66 | 170 | 63% | 16.80 | 163 | 0 | True | 158.6 | 410 |
| LFM3-1.7B | 8,192 | 173 | 70.9 | 105 | 167 | 100% | 16.80 | 163 | 1 | True | 35.4 | 473 |
| Qwen3.5 2B | 2,048 (default) | 122 | 122.6 | 66 | 118 | 52% | 14.54 | 118 | 0 | True | 160.0 | 403 |
| Qwen3.5 2B | 8,192 | 122 | 122.6 | 122 | 117 | 99% | 14.54 | 121 | 0 | True | 46.8 | 451 |
| Qwen3.5 2B | 2,048 (default) | 159 | 122.6 | 66 | 156 | 52% | 14.54 | 118 | 0 | True | 164.0 | 395 |
| Qwen3.5 2B | 8,192 | 159 | 122.6 | 129 | 154 | 100% | 14.54 | 115 | 7 | True | 47.1 | 429 |

### Decode sweep (decode_b8192)

| Model | Prompts | Prompt chunk | Concurrency | vLLM says fit (8K) | Peak running | Peak cache use | Preemptions | All 256 tokens | Median TTFT ms | Median ITL ms | p99 ITL ms | Output tok/s | Over capacity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Gemma 4 E2B | long | 2,048 (default) | 16 | 89.5 | 16 | 10% | 0 | True | 1,474 | 17.5 | 245.0 | 248 |  |
| Gemma 4 E2B | long | 8,192 | 16 | 62.8 | 16 | 11% | 0 | True | 3,820 | 17.3 | 793.3 | 240 |  |
| Gemma 4 E2B | long | 8,192 | 62 | 62.8 | 62 | 39% | 0 | True | 2,434 | 32.2 | 820.8 | 282 |  |
| Gemma 4 E2B | long | 2,048 (default) | 64 | 89.5 | 64 | 38% | 0 | True | 1,860 | 203.9 | 267.4 | 289 |  |
| Gemma 4 E2B | long | 2,048 (default) | 89 | 89.5 | 66 | 40% | 0 | True | 22,152 | 210.0 | 255.6 | 290 | yes |
| LFM3-1.7B | long | 2,048 (default) | 16 | 83.9 | 16 | 15% | 0 | True | 826 | 12.6 | 122.0 | 411 |  |
| LFM3-1.7B | long | 8,192 | 16 | 70.9 | 16 | 16% | 0 | True | 1,710 | 12.5 | 430.7 | 421 |  |
| LFM3-1.7B | long | 2,048 (default) | 64 | 83.9 | 64 | 61% | 0 | True | 1,422 | 156.1 | 163.9 | 413 |  |
| LFM3-1.7B | long | 8,192 | 64 | 70.9 | 64 | 61% | 0 | True | 1,899 | 23.9 | 475.9 | 483 |  |
| LFM3-1.7B | long | 8,192 | 70 | 70.9 | 70 | 67% | 0 | True | 1,924 | 26.8 | 481.9 | 476 |  |
| LFM3-1.7B | long | 2,048 (default) | 83 | 83.9 | 66 | 63% | 0 | True | 12,360 | 159.0 | 165.5 | 408 | yes |
| Qwen3.5 2B | long | 2,048 (default) | 16 | 122.6 | 16 | 13% | 0 | True | 979 | 13.9 | 126.8 | 390 |  |
| Qwen3.5 2B | long | 8,192 | 16 | 122.6 | 16 | 13% | 0 | True | 2,044 | 13.8 | 446.0 | 394 |  |
| Qwen3.5 2B | long | 2,048 (default) | 64 | 122.6 | 64 | 51% | 0 | True | 1,494 | 164.2 | 172.0 | 393 |  |
| Qwen3.5 2B | long | 8,192 | 64 | 122.6 | 64 | 52% | 0 | True | 1,961 | 28.9 | 492.7 | 456 |  |
| Qwen3.5 2B | long | 2,048 (default) | 122 | 122.6 | 66 | 52% | 0 | True | 39,325 | 168.0 | 174.3 | 384 | yes |
| Qwen3.5 2B | long | 8,192 | 122 | 122.6 | 122 | 99% | 0 | True | 2,163 | 46.9 | 541.5 | 447 |  |

## Gemma 4 E2B serving options (gemma_arms)

All with 8,192-token prompt chunks, vLLM's own budget (0.9). Startup numbers come from each arm's server. Graph pool = vLLM's final 'CUDA graph pool memory (actual)' line.

| Arm | Checkpoint | Image | GPU memory | Extra flags | Status | Attention backends | Weights GiB | Graph pool GiB | Largest graph | Graph mode | Cache GiB | Cache tokens | vLLM says fit (8K) | Engine start s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | gemma-4-E2B-it | base | 23028 MiB |  | ready | TRITON_ATTN x35 | 8.95 | 0.34 | 512 | FULL_AND_PIECEWISE | 8.92 | 514,132 | 62.8 | 81 |
| fast-prefill | gemma-4-E2B-it | base | 23028 MiB | --kv-sharing-fast-prefill | ready | TRITON_ATTN x35 | 9.11 | 0.36 | 512 | FULL_AND_PIECEWISE | 8.75 | 504,546 | 61.6 | 105 |
| fast-prefill r1 | gemma-4-E2B-it | base | 23028 MiB | --kv-sharing-fast-prefill | ready | TRITON_ATTN x35 | 9.11 | 0.36 | 512 | FULL_AND_PIECEWISE | 8.75 | 504,546 | 61.6 | 106 |
| flashinfer | gemma-4-E2B-it | flashinfer | 23028 MiB | --attention-backend FLASHINFER | ready | FLASHINFER x35 | 8.95 | 2.69 | 512 | FULL_AND_PIECEWISE | 5.53 | 318,664 | 38.9 | 101 |
| flashinfer+fast-prefill | gemma-4-E2B-it | flashinfer | 23028 MiB | --attention-backend FLASHINFER --kv-sharing-fast-prefill | ready | FLASHINFER x35 | 9.11 | 3.65 | 512 | FULL_AND_PIECEWISE | 4.37 | 252,009 | 30.8 | 127 |
| ple-offload | gemma-4-E2B-it | ple | 23028 MiB | --cpu-offload-gb 5 --cpu-offload-params embed_tokens_per_layer | ready | TRITON_ATTN x35 | 4.58 | 0.34 | 512 | FULL_AND_PIECEWISE | 13.28 | 765,466 | 93.4 | 80 |
| ple-offload+fast-prefill | gemma-4-E2B-it | ple | 23028 MiB | --cpu-offload-gb 5 --cpu-offload-params embed_tokens_per_layer --kv-sharing-fast-prefill | ready | TRITON_ATTN x35 | 4.74 | 0.36 | 512 | FULL_AND_PIECEWISE | 13.11 | 755,880 | 92.3 | 108 |
| triton-fp@fi-image | gemma-4-E2B-it | flashinfer | 23028 MiB | --attention-backend TRITON_ATTN --kv-sharing-fast-prefill | ready | TRITON_ATTN x35 | 9.11 | 0.36 | 512 | FULL_AND_PIECEWISE | 7.85 | 452,671 | 55.3 | 104 |
| fi-fp-cap64 | gemma-4-E2B-it | flashinfer | 23028 MiB | --attention-backend FLASHINFER --kv-sharing-fast-prefill --max-cudagraph-capture-size 64 | ready | FLASHINFER x35 | 9.11 | 0.70 | 64 | FULL_AND_PIECEWISE | 7.51 | 432,845 | 52.8 | 115 |
| fi-fp-cap128 | gemma-4-E2B-it | flashinfer | 23028 MiB | --attention-backend FLASHINFER --kv-sharing-fast-prefill --max-cudagraph-capture-size 128 | ready | FLASHINFER x35 | 9.11 | 1.30 | 128 | FULL_AND_PIECEWISE | 6.90 | 397,713 | 48.5 | 118 |
| fi-fp-cap256 | gemma-4-E2B-it | flashinfer | 23028 MiB | --attention-backend FLASHINFER --kv-sharing-fast-prefill --max-cudagraph-capture-size 256 | ready | FLASHINFER x35 | 9.11 | 2.50 | 256 | FULL_AND_PIECEWISE | 5.63 | 324,745 | 39.6 | 118 |
| fi-fp-sparse128 | gemma-4-E2B-it | flashinfer | 23028 MiB | --attention-backend FLASHINFER --kv-sharing-fast-prefill --compilation-config {"cudagraph_capture_sizes":[1,2,4,8,16,32,48,64,96,128]} | ready | FLASHINFER x35 | 9.11 | 0.64 | 128 | FULL_AND_PIECEWISE | 7.59 | 437,701 | 53.4 | 117 |
| fi-fp-decode-only | gemma-4-E2B-it | flashinfer | 23028 MiB | --attention-backend FLASHINFER --kv-sharing-fast-prefill --compilation-config {"cudagraph_mode":"FULL_DECODE_ONLY"} | failed | FLASHINFER x35 | 9.11 |  | 512 | FULL_DECODE_ONLY | 8.08 | 465,740 | 56.9 |  |
| w4a16+fast-prefill | gemma-4-E2B-it-qat-w4a16-ct | base | 23028 MiB | --kv-sharing-fast-prefill | ready | TRITON_ATTN x35 | 7.36 | 0.36 | 512 | FULL_AND_PIECEWISE | 10.52 | 606,778 | 74.1 | 116 |
| mobile+fast-prefill | gemma-4-E2B-it-qat-mobile-ct | base | 23028 MiB | --kv-sharing-fast-prefill | ready | TRITON_ATTN x35 | 2.44 | 0.41 | 512 | FULL_AND_PIECEWISE | 15.19 | 875,467 | 106.9 | 170 |
| fi-fp-decode-only-cap64 | gemma-4-E2B-it | flashinfer | 23028 MiB | --attention-backend FLASHINFER --kv-sharing-fast-prefill --max-cudagraph-capture-size 64 --compilation-config {"cudagraph_mode":"FULL_DECODE_ONLY"} | ready | FLASHINFER x35 | 9.11 | 0.70 | 64 | FULL_DECODE_ONLY | 8.19 | 472,264 | 57.6 | 115 |
| fi-fp-cap64+ple | gemma-4-E2B-it | fi-ple | 24564 MiB | --attention-backend FLASHINFER --kv-sharing-fast-prefill --max-cudagraph-capture-size 64 --cpu-offload-gb 5 --cpu-offload-params embed_tokens_per_layer | ready | FLASHINFER x35 | 4.74 | 0.71 | 64 | FULL_AND_PIECEWISE | 13.21 | 761,560 | 93.0 | 118 |
| fi-fp-cap64+ple r1 | gemma-4-E2B-it | fi-ple | 23028 MiB | --attention-backend FLASHINFER --kv-sharing-fast-prefill --max-cudagraph-capture-size 64 --cpu-offload-gb 5 --cpu-offload-params embed_tokens_per_layer | ready | FLASHINFER x35 | 4.74 | 0.70 | 64 | FULL_AND_PIECEWISE | 11.87 | 684,179 | 83.5 | 117 |
| fi-fp-sparse128+ple | gemma-4-E2B-it | fi-ple | 23028 MiB | --attention-backend FLASHINFER --kv-sharing-fast-prefill --cpu-offload-gb 5 --cpu-offload-params embed_tokens_per_layer --compilation-config {"cudagraph_capture_sizes":[1,2,4,8,16,32,48,64,96,128]} | ready | FLASHINFER x35 | 4.74 | 0.64 | 128 | FULL_AND_PIECEWISE | 11.95 | 689,035 | 84.1 | 119 |
| triton-fp@fi-image-nofisampler | gemma-4-E2B-it | flashinfer | 23028 MiB | --attention-backend TRITON_ATTN --kv-sharing-fast-prefill VLLM_USE_FLASHINFER_SAMPLER=0 | ready | TRITON_ATTN x35 | 9.11 | 0.36 | 512 | FULL_AND_PIECEWISE | 8.75 | 504,546 | 61.6 | 104 |
| fi-fp-cap64-nofisampler | gemma-4-E2B-it | flashinfer | 23028 MiB | --attention-backend FLASHINFER --kv-sharing-fast-prefill --max-cudagraph-capture-size 64 VLLM_USE_FLASHINFER_SAMPLER=0 | ready | FLASHINFER x35 | 9.11 | 0.70 | 64 | FULL_AND_PIECEWISE | 8.41 | 484,721 | 59.2 | 113 |
| fi-fp-cap64-nofisampler+ple r1 | gemma-4-E2B-it | fi-ple | 23028 MiB | --attention-backend FLASHINFER --kv-sharing-fast-prefill --max-cudagraph-capture-size 64 --cpu-offload-gb 5 --cpu-offload-params embed_tokens_per_layer VLLM_USE_FLASHINFER_SAMPLER=0 | ready | FLASHINFER x35 | 4.74 | 0.71 | 64 | FULL_AND_PIECEWISE | 12.77 | 736,055 | 89.8 | 114 |
| w4a16+ple+fast-prefill | gemma-4-E2B-it-qat-w4a16-ct | ple | 23028 MiB | --cpu-offload-gb 5 --cpu-offload-params embed_tokens_per_layer --kv-sharing-fast-prefill | ready | TRITON_ATTN x35 | 2.98 | 0.36 | 512 | FULL_AND_PIECEWISE | 14.88 | 858,112 | 104.8 | 114 |
| mobile+fi-cap64-nofis | gemma-4-E2B-it-qat-mobile-ct | flashinfer | 23028 MiB | --attention-backend FLASHINFER --kv-sharing-fast-prefill --max-cudagraph-capture-size 64 VLLM_USE_FLASHINFER_SAMPLER=0 | ready | FLASHINFER x35 | 2.44 | 0.71 | 64 | FULL_AND_PIECEWISE | 14.92 | 860,160 | 105.0 | 180 |

### Outputs vs base

8 long prompts, greedy, 256 tokens. Shared start = average share of characters before the first difference.

| Arm | Identical to base | Shared start |
|---|---|---|
| fast-prefill | 8 of 8 | 100% |
| fast-prefill r1 | 8 of 8 | 100% |
| flashinfer | 8 of 8 | 100% |
| flashinfer+fast-prefill | 8 of 8 | 100% |
| ple-offload | 8 of 8 | 100% |
| ple-offload+fast-prefill | 8 of 8 | 100% |
| triton-fp@fi-image | 8 of 8 | 100% |
| fi-fp-cap64 | 8 of 8 | 100% |
| fi-fp-cap128 | 8 of 8 | 100% |
| fi-fp-cap256 | 8 of 8 | 100% |
| fi-fp-sparse128 | 8 of 8 | 100% |
| w4a16+fast-prefill | 6 of 8 | 87% |
| mobile+fast-prefill | 3 of 8 | 66% |
| fi-fp-decode-only-cap64 | 8 of 8 | 100% |
| fi-fp-cap64+ple | 8 of 8 | 100% |
| fi-fp-cap64+ple r1 | 8 of 8 | 100% |
| fi-fp-sparse128+ple | 8 of 8 | 100% |
| triton-fp@fi-image-nofisampler | 8 of 8 | 100% |
| fi-fp-cap64-nofisampler | 8 of 8 | 100% |
| fi-fp-cap64-nofisampler+ple r1 | 8 of 8 | 100% |
| w4a16+ple+fast-prefill | 7 of 8 | 88% |
| mobile+fi-cap64-nofis | 2 of 8 | 75% |

### Load

MiB per running chat comes from the single sampler row with the highest cache use.

| Point | Arm | Peak running | Peak cache use | MiB per running chat | Preemptions | All 256 tokens | Median TTFT ms | p99 TTFT ms | Median ITL ms | p99 ITL ms | Median TPOT ms | Output tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fill-216 | base | 165 | 100% | 55 | 0 | True | 86,767 | 181,437 | 63.8 | 859.4 | 389.3 | 288 |
| fill-216 | fast-prefill | 162 | 100% | 55 | 0 | True | 27,924 | 64,208 | 62.5 | 293.4 | 154.7 | 752 |
| fill-216 | flashinfer | 102 | 100% | 55 | 0 | True | 75,716 | 152,318 | 43.4 | 678.4 | 269.0 | 347 |
| fill-216 | flashinfer+fast-prefill | 80 | 99% | 56 | 0 | True | 30,352 | 61,316 | 40.3 | 229.4 | 91.9 | 802 |
| fill-216 | ple-offload | 216 | 88% | 56 | 0 | True | 86,705 | 175,124 | 77.1 | 861.9 | 389.8 | 292 |
| fill-216 | ple-offload+fast-prefill | 216 | 89% | 56 | 0 | True | 28,319 | 59,166 | 76.4 | 309.7 | 161.0 | 762 |
| fill-216 | fi-fp-cap64 | 139 | 100% | 55 | 0 | True | 23,076 | 54,600 | 54.3 | 241.1 | 129.7 | 859 |
| fill-216 | fi-fp-sparse128 | 140 | 99% | 55 | 0 | True | 22,954 | 54,313 | 54.7 | 240.2 | 129.7 | 861 |
| fill-216 | mobile+fast-prefill | 216 | 77% | 55 | 0 | True | 28,287 | 59,500 | 77.6 | 316.4 | 162.8 | 763 |
| fill-216 | fi-fp-cap64+ple | 216 | 88% | 55 | 0 | True | 22,819 | 48,196 | 71.7 | 256.2 | 136.8 | 913 |
| fill-216 | fi-fp-cap64+ple r1 | 216 | 98% | 56 | 0 | True | 23,228 | 49,189 | 78.1 | 265.0 | 142.3 | 881 |
| fill-216 | fi-fp-sparse128+ple | 216 | 97% | 56 | 0 | True | 23,601 | 49,903 | 77.8 | 265.1 | 143.6 | 872 |
| fill-216 | fi-fp-cap64-nofisampler+ple r1 | 216 | 91% | 56 | 0 | True | 23,614 | 49,894 | 77.9 | 267.9 | 143.5 | 872 |
| fill-216 | mobile+fi-cap64-nofis | 216 | 78% | 55 | 0 | True | 23,279 | 49,536 | 78.8 | 268.8 | 143.5 | 885 |
| long-c16 | base | 16 | 11% | 64 | 0 | True | 3,282 | 12,459 | 17.5 | 820.9 | 53.9 | 240 |
| long-c16 | fast-prefill | 16 | 11% | 64 | 0 | True | 1,008 | 3,866 | 17.4 | 252.2 | 28.1 | 498 |
| long-c16 | flashinfer | 16 | 18% | 64 | 0 | True | 2,609 | 9,897 | 17.5 | 652.8 | 46.2 | 284 |
| long-c16 | flashinfer+fast-prefill | 16 | 23% | 64 | 0 | True | 832 | 3,165 | 17.5 | 208.3 | 26.2 | 542 |
| long-c16 | ple-offload | 16 | 7% | 64 | 0 | True | 3,255 | 12,364 | 17.5 | 815.7 | 53.6 | 241 |
| long-c16 | ple-offload+fast-prefill | 16 | 7% | 64 | 0 | True | 1,022 | 3,920 | 17.4 | 256.1 | 28.2 | 495 |
| long-c16 | triton-fp@fi-image | 16 | 12% | 64 | 0 | True | 1,007 | 3,815 | 17.3 | 251.9 | 28.0 | 500 |
| long-c16 | fi-fp-cap64 | 16 | 13% | 64 | 0 | True | 826 | 3,141 | 17.5 | 206.7 | 26.0 | 544 |
| long-c16 | fi-fp-cap128 | 16 | 14% | 64 | 0 | True | 816 | 3,114 | 17.4 | 203.8 | 25.9 | 548 |
| long-c16 | fi-fp-cap256 | 16 | 18% | 63 | 0 | True | 820 | 3,143 | 17.4 | 205.7 | 26.0 | 546 |
| long-c16 | fi-fp-sparse128 | 16 | 13% | 64 | 0 | True | 823 | 3,136 | 17.5 | 206.2 | 26.0 | 545 |
| long-c16 | mobile+fast-prefill | 16 | 6% | 64 | 0 | True | 1,266 | 3,860 | 9.1 | 254.0 | 19.3 | 660 |
| long-c16 | fi-fp-decode-only-cap64 | 16 | 12% | 64 | 0 | True | 799 | 3,053 | 17.4 | 200.3 | 25.7 | 553 |
| long-c16 | fi-fp-cap64+ple | 16 | 7% | 64 | 0 | True | 821 | 3,164 | 15.6 | 205.6 | 24.2 | 581 |
| long-c16 | fi-fp-cap64+ple r1 | 16 | 8% | 64 | 0 | True | 838 | 3,184 | 17.6 | 210.0 | 26.3 | 539 |
| long-c16 | fi-fp-sparse128+ple | 16 | 8% | 64 | 0 | True | 845 | 3,244 | 17.6 | 211.9 | 26.4 | 536 |
| long-c16 | triton-fp@fi-image-nofisampler | 16 | 11% | 64 | 0 | True | 979 | 3,763 | 17.2 | 246.1 | 27.6 | 507 |
| long-c16 | fi-fp-cap64-nofisampler | 16 | 12% | 64 | 0 | True | 813 | 3,122 | 17.4 | 203.9 | 25.8 | 548 |
| long-c16 | fi-fp-cap64-nofisampler+ple r1 | 16 | 7% | 64 | 0 | True | 853 | 3,228 | 17.6 | 213.5 | 26.4 | 536 |
| long-c16 | mobile+fi-cap64-nofis | 16 | 7% | 63 | 0 | True | 1,029 | 3,146 | 9.1 | 206.1 | 17.3 | 750 |
| long-c64 | base | 64 | 40% | 57 | 0 | True | 2,488 | 50,333 | 33.1 | 840.7 | 217.4 | 277 |
| long-c64 | fast-prefill | 64 | 41% | 57 | 0 | True | 797 | 15,705 | 32.9 | 267.4 | 86.1 | 700 |
| long-c64 | fast-prefill r1 | 64 | 41% | 57 | 0 | True | 797 | 15,813 | 33.0 | 267.6 | 86.2 | 699 |
| long-c64 | flashinfer | 64 | 64% | 57 | 0 | True | 1,987 | 39,958 | 31.8 | 670.0 | 177.4 | 339 |
| long-c64 | flashinfer+fast-prefill | 64 | 82% | 57 | 0 | True | 663 | 12,970 | 31.8 | 221.9 | 74.9 | 805 |
| long-c64 | ple-offload | 64 | 27% | 57 | 0 | True | 2,463 | 49,884 | 33.0 | 831.5 | 215.7 | 279 |
| long-c64 | ple-offload+fast-prefill | 64 | 27% | 57 | 0 | True | 804 | 15,947 | 32.8 | 270.3 | 86.8 | 694 |
| long-c64 | triton-fp@fi-image | 64 | 45% | 58 | 0 | True | 797 | 15,714 | 32.9 | 267.3 | 85.9 | 700 |
| long-c64 | fi-fp-cap64 | 64 | 48% | 57 | 0 | True | 654 | 12,885 | 31.8 | 218.6 | 74.5 | 812 |
| long-c64 | fi-fp-cap128 | 64 | 52% | 57 | 0 | True | 653 | 12,793 | 31.7 | 218.3 | 73.9 | 814 |
| long-c64 | fi-fp-cap256 | 64 | 63% | 58 | 0 | True | 658 | 12,865 | 31.7 | 221.1 | 74.6 | 809 |
| long-c64 | fi-fp-sparse128 | 64 | 47% | 57 | 0 | True | 652 | 12,879 | 31.8 | 218.2 | 74.2 | 812 |
| long-c64 | w4a16+fast-prefill | 64 | 34% | 57 | 0 | True | 806 | 15,852 | 28.6 | 270.6 | 83.4 | 724 |
| long-c64 | mobile+fast-prefill | 64 | 23% | 58 | 0 | True | 812 | 15,866 | 27.5 | 271.9 | 83.0 | 729 |
| long-c64 | fi-fp-decode-only-cap64 | 64 | 43% | 57 | 0 | True | 644 | 12,532 | 31.7 | 215.1 | 73.2 | 824 |
| long-c64 | fi-fp-cap64+ple | 64 | 27% | 58 | 0 | True | 653 | 12,848 | 28.4 | 219.0 | 71.5 | 841 |
| long-c64 | fi-fp-cap64+ple r1 | 64 | 30% | 58 | 0 | True | 665 | 13,088 | 32.0 | 222.5 | 75.3 | 801 |
| long-c64 | fi-fp-sparse128+ple | 64 | 30% | 57 | 0 | True | 675 | 13,254 | 32.0 | 226.1 | 75.9 | 793 |
| long-c64 | triton-fp@fi-image-nofisampler | 64 | 41% | 57 | 0 | True | 778 | 15,373 | 32.7 | 261.1 | 84.8 | 712 |
| long-c64 | fi-fp-cap64-nofisampler | 64 | 42% | 57 | 0 | True | 653 | 12,809 | 31.8 | 218.1 | 74.1 | 813 |
| long-c64 | fi-fp-cap64-nofisampler+ple r1 | 64 | 28% | 57 | 0 | True | 675 | 13,286 | 31.9 | 226.2 | 76.2 | 793 |
| long-c64 | w4a16+ple+fast-prefill | 64 | 24% | 57 | 0 | True | 840 | 16,508 | 29.1 | 281.3 | 86.6 | 700 |
| long-c64 | mobile+fi-cap64-nofis | 64 | 24% | 57 | 0 | True | 883 | 12,938 | 26.0 | 221.6 | 70.0 | 861 |
| long-c160 | base | 160 | 97% | 56 | 0 | True | 3,467 | 127,834 | 827.3 | 870.1 | 541.5 | 285 |
| long-c160 | fast-prefill | 160 | 99% | 56 | 0 | True | 1,395 | 41,416 | 260.9 | 303.1 | 200.8 | 756 |
| long-c160 | flashinfer | 102 | 100% | 55 | 0 | True | 49,393 | 108,856 | 43.7 | 684.9 | 283.0 | 344 |
| long-c160 | flashinfer+fast-prefill | 80 | 100% | 57 | 0 | True | 26,752 | 41,398 | 40.9 | 231.3 | 95.7 | 798 |
| long-c160 | ple-offload | 160 | 65% | 56 | 0 | True | 3,443 | 126,673 | 820.4 | 861.8 | 536.8 | 288 |
| long-c160 | ple-offload+fast-prefill | 160 | 66% | 56 | 0 | True | 1,213 | 41,894 | 262.0 | 303.3 | 202.3 | 753 |
| long-c160 | fi-fp-cap64 | 139 | 100% | 55 | 0 | True | 6,717 | 40,887 | 55.6 | 244.1 | 148.5 | 876 |
| long-c160 | fi-fp-sparse128 | 140 | 100% | 56 | 0 | True | 6,243 | 40,783 | 56.2 | 245.9 | 150.3 | 875 |
| long-c160 | mobile+fast-prefill | 160 | 57% | 56 | 0 | True | 1,235 | 42,234 | 261.7 | 309.0 | 205.4 | 745 |
| long-c160 | fi-fp-cap64+ple | 160 | 66% | 56 | 0 | True | 1,019 | 34,146 | 212.3 | 254.5 | 170.7 | 889 |
| long-c160 | fi-fp-cap64+ple r1 | 160 | 73% | 56 | 0 | True | 1,043 | 34,788 | 214.9 | 260.8 | 175.5 | 863 |
| long-c160 | fi-fp-sparse128+ple | 160 | 73% | 56 | 0 | True | 1,047 | 35,248 | 219.9 | 262.2 | 177.3 | 854 |
| long-c160 | fi-fp-cap64-nofisampler+ple r1 | 160 | 68% | 56 | 0 | True | 1,046 | 35,313 | 220.5 | 261.6 | 176.8 | 857 |
| long-c160 | mobile+fi-cap64-nofis | 160 | 58% | 56 | 0 | True | 1,034 | 34,630 | 214.8 | 259.2 | 175.1 | 871 |
| short-c1 | fast-prefill r1 | 1 | 0% | 13 | 0 | True | 37 | 45 | 12.0 | 12.7 | 12.0 | 83 |
| short-c1 | w4a16+fast-prefill | 1 | 0% | 13 | 0 | True | 48 | 53 | 6.5 | 7.3 | 6.5 | 151 |
| short-c1 | mobile+fast-prefill | 1 | 0% | 14 | 0 | True | 42 | 44 | 4.3 | 4.8 | 4.3 | 226 |
| short-c1 | w4a16+ple+fast-prefill | 1 | 0% | 13 | 0 | True | 47 | 48 | 6.6 | 7.4 | 6.6 | 149 |
| short-c16 | fast-prefill r1 | 16 | 2% | 13 | 0 | True | 225 | 307 | 14.2 | 15.4 | 14.4 | 1,048 |
| short-c16 | w4a16+fast-prefill | 16 | 2% | 13 | 0 | True | 249 | 330 | 7.9 | 10.1 | 8.2 | 1,753 |
| short-c16 | mobile+fast-prefill | 16 | 1% | 14 | 0 | True | 270 | 313 | 5.8 | 7.0 | 5.9 | 2,309 |
| short-c16 | w4a16+ple+fast-prefill | 16 | 1% | 13 | 0 | True | 254 | 334 | 8.0 | 9.3 | 8.3 | 1,728 |
