# Final project: experiment list

Updated 2026-12-05 (proposed model mix and quantization runs). Assignment: [Final Project Instructions](https://maven.com/goabiaryan/inferencing/3/syllabus/modules/1f322c/3qjme8h6ef).

The required project comes first: one app, a gateway (guard, admit, place, queue, overflow), two vLLM workers, live `/metrics`, and a warmup proof. Everything below is extra. Each experiment answers a question the assignment already asks, mainly Part 1's "if you switched the model, say what that did to bytes/token" and "which limiter do you expect first."

## The experiments at a glance

1. **Architecture vs. KV memory:** six models, one per attention design (Qwen3 1.7B, MiniCPM5 2B, Olmo 3 7B, Gemma 4 E2B, Qwen3.5 2B, Nemotron 3 Nano 4B). Predict KV bytes per token, then check vLLM's numbers.
2. **Quantization:** Test A (Qwen3.5 4B bf16 vs. 9B AWQ 4-bit), Test B (Gemma 4 E4B bf16 vs. 12B QAT 4-bit), each with FP8 KV cache on and off.
3. **g5 vs. g6:** same runs on the A10G and L4 (native FP8, half the bandwidth).
4. **Speculative decoding:** Gemma 4 with its official draft ("assistant") model vs. without.
5. **Decision models (small, memory only):** one classification done as a one-step decision vs. as a generated answer; compare KV memory held and for how long.

Every run uses the same public Q&A benchmark (see "Benchmark data") so quality and speed are comparable across experiments and across the engine settings from class.

Rule for every comparison: report speed per token (time to first token, time per output token, tokens per second), never total wall-clock seconds across models. Quote warm numbers only.

## Hardware

| | g5.xlarge (have it) | g6.xlarge |
|---|---|---|
| GPU | NVIDIA A10G, 24 GB (Ampere) | NVIDIA L4, 24 GB (Ada) |
| Memory bandwidth | about 600 GB/s | about 300 GB/s |
| Native FP8 math | No | Yes |
| Price | about $1.01/hr | about $0.80/hr |

Same memory, so the capacity math is the same. The question is speed: the L4 can run FP8 natively, but has about half the memory bandwidth, and token generation (decode) is mostly limited by bandwidth.

## Experiment 1: KV memory by architecture

**Question:** how much GPU memory does each token of context take, and how many requests fit?

**Method:** for each model, predict KV bytes per token from `config.json`, then start vLLM and compare against the KV cache size it reports at startup and the `vllm:` cache metrics under the same load. Then run the app's real traffic and record requests running at once, time to first token and tokens per second.

Formula for a standard attention layer: `2 (K and V) × KV heads × head size × 2 bytes (bf16)`, summed over layers that keep a cache for every token.

### Predicted bytes per token (bf16, from each model's config)

| Model | Architecture | KV per token | 8K-token request | bf16 weights | License |
|---|---|---|---|---|---|
| TinyLlama 1.1B (current) | Standard, GQA (4 KV heads) | 22 KiB | 0.17 GiB | 2.2 GB | Apache 2.0 |
| Qwen3 1.7B | Standard, GQA | 112 KiB | 0.88 GiB | 4.1 GB | Apache 2.0 |
| Qwen3 4B Instruct 2507 | Standard, GQA | 144 KiB | 1.12 GiB | 8.0 GB | Apache 2.0 |
| Llama 3.2 1B Instruct | Standard, GQA | 32 KiB | 0.25 GiB | 2.5 GB | Llama 3.2 Community (gated) |
| Llama 3.2 3B Instruct | Standard, GQA | 112 KiB | 0.88 GiB | 6.4 GB | Llama 3.2 Community (gated) |
| Ministral 3 3B Instruct | Standard, GQA | 104 KiB | 0.81 GiB | 7.7 GB | Apache 2.0 |
| Granite 4.1 / 4.2 3B | Standard, GQA | 80 KiB | 0.62 GiB | 6.8 to 7.3 GB | Apache 2.0 |
| MiniCPM5 2B | Llama architecture, only 2 KV heads | 42 KiB | 0.33 GiB | 5.0 GB | Apache 2.0 |
| Gemma 4 E2B it | Sliding window (512 tokens) on 4 of 5 layers, plus last 20 layers reuse earlier layers' KV | 6 KiB, plus about 6 MiB fixed per request | 0.05 GiB | 10.2 GB (5.1B stored params) | Apache 2.0 |
| Gemma 4 E4B it | Same design | 16 KiB, plus about 20 MiB fixed per request | 0.12 GiB | 16.0 GB | Apache 2.0 |
| Qwen3.5 2B | Hybrid: 3 of 4 layers are linear attention (Gated DeltaNet, fixed-size state) | 12 KiB, plus fixed state per request | 0.09 GiB | 4.5 GB | Apache 2.0 |
| Qwen3.5 4B | Same design | 32 KiB, plus fixed state | 0.25 GiB | 9.3 GB | Apache 2.0 |
| Granite 4.0-H 1B | Hybrid: 36 Mamba-2 layers, 4 attention layers | 8 KiB, plus fixed state | 0.06 GiB | 2.9 GB | Apache 2.0 |
| Granite 4.0-H micro (3B) | Same design | 8 KiB, plus fixed state | 0.06 GiB | 6.4 GB | Apache 2.0 |
| MiniCPM3 4B | Multi-head latent attention (MLA, compressed KV) | 35 KiB on paper; about 930 KiB as vLLM caches it (see below) | 7.3 GiB in vLLM | about 8 GB | Apache 2.0 |
| Olmicro 2.7B base (Ai2, 2026-11-30) | Hybrid: 4 of 5 layers Gated DeltaNet, no position encoding | 24 KiB, plus fixed state | 0.19 GiB | 5.4 GB | Apache 2.0 |
| Olmo 3 7B Instruct | Sliding window (4,096) on 3 of 4 layers, full multi-head attention (32 KV heads) | 128 KiB, plus about 1.5 GiB per request for the windowed layers | 1.0 GiB plus 1.5 GiB | 14.6 GB | Apache 2.0 |
| Falcon-H1 1.5B Instruct | Hybrid: attention and Mamba-2 side by side | 24 KiB if every layer has attention (check) | 0.19 GiB | 3.1 GB | Falcon LLM license (read first) |

Notes:
- Llama 3.2 numbers come from its published architecture (config is gated, so not pulled).
- Gemma 4 assumes the full-attention layers use 1 KV head (E2B) or 2 (E4B), because `num_global_key_value_heads` is empty in the config. Confirm against vLLM's reported cache size.
- "Fixed state per request" for hybrid models does not grow with length. vLLM stores it in the same cache pool, so the real number of requests that fit may differ from the per-token math. Measuring that difference is part of the experiment.
- **MiniCPM3 in vLLM:** the paper design caches a compressed 288-value vector per layer. vLLM's `minicpm3.py` expands it back to 40 full heads before caching, so the engine stores roughly 27× more than the paper says. Good example of paper math vs. what the engine actually does.

### vLLM support (checked against vLLM `main` model registry, 2026-12-05)

- Supported natively: Qwen3, Qwen3.5, Gemma 4, Llama, Ministral 3, Granite 4.1/4.2, Granite 4.0-H, MiniCPM3, MiniCPM5 (Llama class), Falcon-H1, Olmo 3, Olmo Hybrid.
- Through vLLM's Transformers fallback: SmolLM3.
- Not listed: Olmicro. Try it, but expect it may not load yet. It is also base-only, so not a good chat model for the app.
- The EC2 box runs vLLM 0.13.0 on Python 3.10.12. The newest vLLM (0.34.0) requires Python 3.11 or newer, so upgrading means a new virtualenv with a newer Python (for example via uv). Qwen3.5, Gemma 4, Nemotron 3 Nano and Olmo 3 likely need it. Keep the 0.13 env until the main project works.

### Proposed mix (one per design, 2026-12-05)

| Model | Design it represents | KV per token | Fits two workers? |
|---|---|---|---|
| Qwen3 1.7B | Standard attention, shared KV heads (GQA). Baseline and main app model | 112 KiB | Yes |
| MiniCPM5 2B | Same Llama design, but only 2 KV heads | 42 KiB | Yes |
| Olmo 3 7B Instruct | No head sharing (32 KV heads, one per attention head), sliding window on 3 of 4 layers | 128 KiB, plus about 1.5 GiB per request | No: 14.6 GB, one worker only |
| Gemma 4 E2B it | Sliding window (512) plus later layers reusing earlier layers' KV | 6 KiB, plus about 6 MiB per request | Only as the 4-bit QAT build (8.3 GB) |
| Qwen3.5 2B | Linear attention on 3 of 4 layers | 12 KiB, plus fixed state | Yes |
| NVIDIA Nemotron 3 Nano 4B | Mamba hybrid: 21 Mamba, 17 MLP, 4 attention layers out of 42 | 16 KiB, plus fixed state | Yes (7.95 GB) |

Nemotron 3 Nano 4B: from `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` config (`NemotronHForCausalLM`, 8 KV heads, head size 128, in vLLM's registry). License: NVIDIA Open Model License (not Apache; read it). An FP8 build exists: `nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8`.

Added 2026-12-15:

| Model | Design | KV per token | Size | License | vLLM |
|---|---|---|---|---|---|
| `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` | Looped: input block, a shared recurrent block run 1, 2 or 4 times, output block; sliding window 1,024 plus full layers | Grows with loops in the default `per_loop` cache mode; the card says last-loop caching keeps one cache per recurrent layer, so no KV overhead vs. a non-looped model | 7.95 GB | OpenMDW 1.1 (commercial use allowed; read it) | Native (`DoryForCausalLM`) |

Dory is a new experiment by itself: same weights, more loops = more compute per token, and KV either grows per loop or stays flat. Measure loops 1/2/4 × cache mode on KV size, requests that fit, time per output token and HotpotQA score. Exact flag names for loop count and cache mode: check the model card and vLLM's `dory.py`.

Not added:
- `microsoft/Aion-1.0-Instruct-2.3B`: a second "mostly sliding window" model next to Gemma 4, not in vLLM's registry (custom code), and weaker on knowledge (MMLU-Pro 33.35 on its card vs. 55.3 for Qwen3.5 2B non-thinking).
- `Zyphra/ZAYA1.5-8B-Diffusion` (and the AtomicChat INT4 g32 build, 7.45 GB): BF16 (19.02 GB) does not fit 24 GB; the 4-bit build would, but the self-speculative `single_forward` mode, the reason to test it, only launched on Blackwell, H200, DGX Spark and AMD. Without it the model is just a plain MoE.
- `google/diffusiongemma-26B-A4B-it`: 51.65 GB BF16; the smallest vLLM-ready builds (RedHatAI NVFP4 18.05 GB, FP8-dynamic 27.2 GB) leave little or no room on 24 GB for the vision tower, activations and KV, and NVFP4 is a Blackwell format.

Looped models ruled out: `ByteDance/Ouro-1.4B` / `Ouro-2.6B` (Apache 2.0, 4 loops, but vLLM lists them under previously supported models, last version 0.26.0, so not in 0.34); `tomg-group-umd/huginn-0125` (Apache 2.0, 15.65 GB, not in vLLM).

Dropped:
- Llama 3.2, Ministral 3, Granite 4.1/4.2: same design as Qwen3, so one baseline covers them. MiniCPM5 already is the Llama architecture.
- Granite 4.0-H: same Mamba-hybrid idea as Nemotron 3 Nano; Nemotron is the one kept.
- Optional if time allows: MiniCPM3 4B (MLA, paper vs. engine gap), Olmicro 2.7B (not in vLLM's registry yet), Falcon-H1.

## Experiment 2: quantization

**Question:** what does each kind of compression save, where, and what does it cost in speed and answer quality?

Two separate knobs:
- **Weight quantization** shrinks the model and leaves more memory for KV.
- **KV cache quantization** (`--kv-cache-dtype fp8`) halves KV bytes per token directly. vLLM supports it on CUDA 11.8+. Default scales need no calibration; calibrated scales (via llm-compressor) are recommended for accuracy.

### Where weight-quantized versions come from

1. **Ready-made on Hugging Face** (download and serve, nothing to run). Official ones found:
   - Qwen3: `Qwen/Qwen3-1.7B-FP8`, `Qwen/Qwen3-1.7B-GPTQ-Int8`, `Qwen/Qwen3-4B-FP8`, `Qwen/Qwen3-4B-AWQ`
   - Gemma 4: `google/gemma-4-E2B-it-qat-w4a16-ct`, `google/gemma-4-E4B-it-qat-w4a16-ct` (trained with quantization in mind)
   - Granite: `granite-4.1-3b-fp8`, `granite-4.2-3b-fp8` (the `nvfp4` and `mxfp4` builds need newer Blackwell GPUs)
   - Falcon-H1: GPTQ Int4 and Int8 builds
   - MiniCPM: `MiniCPM5-2B-GPTQ`, `MiniCPM3-4B-GPTQ-Int4`
   - Not found: official FP8 for Qwen3.5 2B/4B or Granite 4.0-H 1B
   - Skip: Meta's Llama 3.2 SpinQuant/QLoRA INT4 builds, which target ExecuTorch on phones, not vLLM
2. **vLLM quantizes at load time:** `--quantization fp8_per_tensor` (and similar), or bitsandbytes. No separate step. Speed depends on GPU support; check on the A10G vs. L4.
3. **Make your own** with llm-compressor (AWQ, GPTQ, FP8). Needs a small calibration set and a GPU run. For 1 to 4B models, likely minutes.

### Runs (two 4-bit tests, three points each)

Both 4-bit formats keep activations in 16-bit and use vLLM's 4-bit kernels, which need compute capability 8.0 or newer. A10G (8.6) and L4 (8.9) both qualify, so both runs work on g5 and g6.

Each test has three points, so the effect of 4-bit on one model is separate from the effect of a bigger model:

| Test | Small, 16-bit | Small, 4-bit | Big, 4-bit |
|---|---|---|---|
| A (Qwen3.5) | `Qwen/Qwen3.5-4B` | `QuantTrio/Qwen3.5-4B-AWQ` (6.07 GB, Apache 2.0, same uploader and method as the 9B) | `QuantTrio/Qwen3.5-9B-AWQ` |
| B (Gemma 4) | `google/gemma-4-E4B-it` | `google/gemma-4-E4B-it-qat-w4a16-ct` (11.51 GB, official) | `google/gemma-4-12B-it-qat-w4a16-ct` |

Small 16-bit vs. small 4-bit = cost of quantization. Small 4-bit vs. big 4-bit = value of a bigger model at the same compression.

**Test A: bigger model in 4-bit vs. smaller model in full precision, same KV design**

| | Qwen3.5 4B (bf16) | Qwen3.5 9B AWQ 4-bit |
|---|---|---|
| Repo | `Qwen/Qwen3.5-4B` | `QuantTrio/Qwen3.5-9B-AWQ` (community build, Apache 2.0) |
| Files on disk | about 9.3 GB | 12.38 GB (AWQ, 4-bit, group size 128) |
| KV per token | 32 KiB | 32 KiB (same 8 full-attention layers, 4 KV heads, head size 256) |
| Workers on 24 GB | One (or two, tight) | One |

Only the weights differ, so any difference in requests-that-fit comes from weight memory, and any quality difference comes from size vs. compression. The 9B file is larger than 9B × 4 bits because some parts stay in 16-bit (likely the vision encoder and embeddings; check the model card). Both are multimodal checkpoints; check vLLM's option to turn off image inputs so it doesn't reserve memory for them.

**Test B: bigger Gemma in 4-bit vs. smaller Gemma in full precision**

| | Gemma 4 E4B it (bf16) | Gemma 4 12B it QAT 4-bit |
|---|---|---|
| Repo | `google/gemma-4-E4B-it` | `google/gemma-4-12B-it-qat-w4a16-ct` |
| Files on disk | about 16.0 GB | 10.26 GB (compressed-tensors, 4-bit weights, 16-bit activations) |
| Sliding-window layers | 35 layers, window 512, 2 KV heads; last 18 layers reuse earlier KV | 40 layers, window 1024, 8 KV heads, no reuse |
| Full-attention layers | 7 | 8, with 1 KV head of size 512 and keys reused as values (`attention_k_eq_v`) |
| KV per token (full layers) | about 16 KiB | about 8 KiB (16 KiB if vLLM stores K and V separately) |
| Fixed KV per request (window) | about 20 MiB | about 320 MiB |
| Workers on 24 GB | One | One |

Unlike Test A, the KV designs differ, so separate the two effects: weights (12B saves about 6 GB) vs. per-request window memory (12B costs about 300 MiB more per request). QAT means Google trained the model with quantization in mind. "E4B" means about 4B effective parameters; it stores about 8B because of per-layer embeddings. Optional third point: `google/gemma-4-E2B-it` vs. its QAT build, to isolate 4-bit on one model.

**KV cache quantization, on and off, for both tests:** `--kv-cache-dtype auto` (16-bit) vs. `fp8`. Optional: `turboquant_4bit_nc` (4-bit keys and values), listed in vLLM `main` (check it exists in 0.34).

Why KV usually stops at 8-bit (from vLLM's [TurboQuant study](https://vllm.ai/blog/2026-05-11-turboquant), H100s):
- KV errors compound: every new token attends to every cached token, so rounding error grows with length. The study's 3-bit variants lost up to about 30% on 128K to 256K contexts and about 20 points on hard reasoning; 4-bit lost a little (about 96% accuracy kept).
- FP8 runs attention on FP8 hardware directly. 3 to 4-bit formats only shrink storage and must convert back to 16-bit before every attention step, which cost 10% to 68% latency and dropped throughput to 66% to 80% of bf16.
- 4-bit helps only when memory is the bottleneck: under burst load on a full GPU it cut p99 time to first token about 5× vs. bf16, but FP8 was faster still.
- On the A10G (no FP8 math), FP8 KV likely acts like storage-only compression, with conversion overhead, while the L4 can compute in FP8. Measure both; this ties into Experiment 3.


## Experiment 3: g5 vs. g6 (A10G vs. L4)

Same model, same app traffic, both instances. Prediction: g6 is faster for FP8 compute-heavy work (long prompts), slower at token generation because of lower bandwidth. Record cost per 1,000 answered questions. Start and stop the g6 for each session.

## Experiment 4: speculative decoding (Gemma 4)

**What:** a small draft model guesses several tokens ahead and the main model checks them in one pass. Output is identical; decode can be faster.

**Models:** Google's official drafters, e.g. `google/gemma-4-E4B-it-assistant` and `google/gemma-4-E2B-it-assistant` (multi-token prediction; the model card claims up to 3× faster decoding with the same quality). vLLM `main` has a `Gemma4MTPModel` entry in its registry; check the exact flags in vLLM 0.34's speculative decoding docs.

**Measure:** time per output token, acceptance rate (from `vllm:spec_decode_*` metrics), extra GPU memory for the drafter, and how many requests fit at once with and without it. Run at low and high load: speculation helps most when the GPU has spare compute (few requests at once) and can hurt when it's busy.

## Experiment 5: decision models (memory only, keep it small)

**What:** a decision model returns probabilities over fixed options in one forward pass instead of generating text. Hugging Face's [Decision Models post](https://huggingface.co/blog/decision) says Transformers' decision pipeline also works with ordinary language models: it builds the prompt, reads the answer-label logits in one batched pass and applies softmax. llama.cpp also serves decision models.

**Test:** one classification on the app's traffic (for example "answerable from the notes / off topic / unsafe"), done with Qwen3.5 2B as a decoder and with its decision version (see below):
- decision: `max_tokens=1` with `logprobs`, read the option probabilities
- generated: ask for a JSON answer

**Measure:** output tokens, how long each request holds KV memory (time between first and last token), KV cache use under load, and requests running at once. Optional: accuracy on a small labeled set.

**Data: HotpotQA covers both models.** The validation set (7,405 questions) has two decision tasks with gold labels, next to the normal answer task:
- Paragraph relevance: `supporting_facts` names the 2 relevant paragraphs out of the 10 in `context`. As a decision, ask "is this paragraph needed?" (yes/no) per paragraph, or "which paragraph?" over all 10. This is the app's reranking step.
- Yes/no answers: 1,487 questions are `comparison` type, and some of them have yes/no answers (count not checked yet) (for example "Were Scott Derrickson and Ed Wood of the same nationality?" → yes).

Same questions, same paragraphs, so a decoder answering and a decision model choosing share one prompt set.

**Run on both GPUs.** A decision call is all prompt processing (prefill), which is limited by compute, not memory bandwidth. The L4's advantage shows up only with FP8 math (FP8 weights and activations); at bf16, expect the A10G and L4 to be closer. Many simultaneous decision calls batch into large prefills, which is exactly where FP8 compute would help.

**Decision model: `vllm-sr/d3.1-nano`** (Apache 2.0, 4.43 GB, built on `Qwen/Qwen3.5-2B`, the same base as the decoder). From the vLLM Semantic Router team. On the [Jev Decision Index](https://huggingface.co/spaces/multimodalart/jev-decision-index) it is the best Apache-licensed Qwen3.5-2B decision model (accuracy 0.765, calibration error 0.028; its Retrieval area score is 72.79, the closest area to HotpotQA paragraph choice). Higher-ranked 2B entries are non-commercial licenses (Starlord 2B, CC BY-NC-ND; PKU-KCL-Meteor 2B, CC BY-NC).

Serving: it runs through Transformers remote code (`model.system_one(...)`) or the `vllm-sr` package, not plain `vllm serve`. The card reports p50 462 ms, p90 776 ms per request on one MI300X. Because its serving stack is not vLLM, use it for **accuracy and calibration only**; its speed numbers would measure its serving code, not the method. Three setups:
1. Qwen3.5 2B generating a short answer in vLLM (decoder baseline).
2. Qwen3.5 2B in vLLM with `max_tokens=1` and `logprobs` (decision readout, same engine, untrained).
3. d3.1-nano (trained decision model; accuracy and calibration only).

1 vs. 2 isolates generation cost on the same engine; 2 vs. 3 shows what decision training buys in accuracy and calibration.

**Prompt layout × prefix caching (setup 2 only, 4 runs).** Decision models put a shared prefix first and process it once, then attach each question as its own suffix ([Wolfe, Decision Models](https://cameronrwolfe.substack.com/p/decision-models)). Usually the document is the prefix; Decider also tried putting the questions first so one question set is cached across many documents, at a slight accuracy cost (no number given). On HotpotQA paragraph relevance the two layouts are:
- Document first: one example's 10 paragraphs are the cached prefix; each decision question is a suffix.
- Question first: the HotpotQA question is the cached prefix; each of the 10 paragraphs is a short suffix scored against it.

Run each layout with vLLM prefix caching on and off, on the same HotpotQA examples. Measure requests per second, time to answer, prefix-cache hit rate (`/metrics`), KV cache use and accuracy. Both layouts are only prompt order, so no new model is needed.

Not added: `StrandsAgents/strands-decider-2B-qwen3.5-v1-2610` (Apache 2.0; 0.832 on held-out HotpotQA; tested on an L4) and Kev 0.8B/4B (Apache 2.0, LoRA + pointer head). Both run on their own serving code, so they add accuracy points, not inference findings; d3.1-nano already covers that. Larger decision models in Wolfe's survey (Mammoth-1, Elephant-1, Bison-1, Clef, Nimble 9B) do not fit 24 GB in bf16 or have non-commercial or "other" licenses.

Background papers: [Releasing the Inner Jev](https://arxiv.org/abs/2610.17205), [LLM-as-Jev](https://arxiv.org/abs/2610.02076), [Large Decision Models](https://arxiv.org/abs/2610.15501).

## Benchmark data

Use public Q&A sets with known answers, so every run reports quality and speed on the same questions.

| Dataset | Shape | Why | License |
|---|---|---|---|
| `rajpurkar/squad_v2` | One Wikipedia paragraph, several questions about it, some unanswerable | Several questions share one paragraph, so putting the paragraph first gives natural shared prefixes for prefix caching. Short prompts. Exact match and F1 scores. | CC BY-SA 4.0 |
| `hotpotqa/hotpot_qa` (distractor) | One question plus 10 paragraphs, 2 of them relevant | Looks like a RAG request: about 1,000 to 1,500 prompt tokens, mostly unique. Exact match and F1. | CC BY-SA 4.0 |
| `deepmind/narrativeqa` or `THUDM/LongBench` | Long documents (thousands of tokens) | Long-context runs: KV pressure, chunked prefill, the 32K-retrieve case in Part 5. | Apache 2.0 (NarrativeQA); check LongBench per subset |

**Pick: HotpotQA (distractor) as the one dataset.** Its paragraphs become the app's document store, so the app and the benchmark are the same traffic. Shared prefix comes from the system prompt; long prompts come from raising how many paragraphs are retrieved (k). SQuAD v2 and the long-document sets are only needed if a specific test calls for them. Sample a fixed few hundred questions per set, save them with seeds, and reuse the same files in every experiment.

**Speed:** drive the gateway with these prompts (the assignment requires app traffic). For engine-only runs, `vllm bench serve --dataset-name custom` reads a JSONL of prompts, so the same questions can go straight to vLLM. Its built-in `sharegpt` and `prefix_repetition` sets are the standard serving benchmarks if a generic comparison is needed.

**Engine settings from class to sweep on the baseline model:** `--max-num-seqs`, `--max-num-batched-tokens` (chunked prefill), `--enable-prefix-caching` on and off, `--gpu-memory-utilization`, `--max-model-len`, and `--kv-cache-dtype`. Report time to first token, time per output token, throughput, and p99 by traffic class, plus exact match and F1.

## Code layout

One shared app and gateway, one folder per experiment that reuses them:

```
app/            # Q&A app; calls only the gateway
control/        # guard / admit / place / queue / warmup
cluster/        # how the two vLLM workers come up
bench/          # 01_build_question_sets.py, 02_run_load.py, 03_score_answers.py (shared by all experiments)
experiments/
  01_architecture/   # one config per model, run script, results/
  02_quantization/
  03_g5_vs_g6/
  04_spec_decoding/
  05_decision/
notebook/       # Part 5 scrape notebook
DESIGN.md
plots/  metrics/
```

Each experiment folder holds only a config (model, engine flags, which question set) and its results; the code lives in `bench/` so every run is measured the same way.

## Side note: diffusion language models

Not part of the project. vLLM supports DiffusionGemma natively, but only the 26B-A4B size exists: bf16 is about 52 GB and the FP8 build is about 26 GB, so neither fits 24 GB. The 4-bit NVFP4 builds need Blackwell. A g6e (L40S, 48 GB) with the FP8 build could run it. LLaDA and Dream are not in vLLM's registry; [Mosaic](https://github.com/flashserve/Mosaic) is a vLLM fork for them.

## Open questions

- Main app model: Qwen3 1.7B (my pick).
- App documents: course notes, or the benchmark paragraphs themselves (SQuAD/HotpotQA), so the app and the benchmark are the same traffic?
- Model downloads need the NAT gateway up; batch them into one session.

## Sources

- Model configs and licenses: Hugging Face `config.json` and model API for each model listed, pulled 2026-12-05.
- vLLM model registry: https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/registry.py
- vLLM MiniCPM3 attention: https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/minicpm3.py
- vLLM FP8 KV cache: https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/
- vLLM online quantization: https://github.com/vllm-project/vllm/blob/main/docs/features/quantization/online.md
- Olmicro release: https://allenai.org/blog/olmicro
- DiffusionGemma in vLLM: https://vllm.ai/blog/2026-06-10-diffusion-gemma
