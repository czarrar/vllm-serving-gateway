# 07 Warmup

`control/warmup.py`, `Warmup`, started by `control/gateway.py` (`lifespan()`). A worker gets no user traffic until the gateway has declared it warm: its time to first token, measured on practice requests, has stopped improving. This answers the cold-start half of the assignment's Part 6 question, "is it actually warm?" (the other half is about a decode replica after a KV hop; we don't hop, since each request runs on one worker), and her point that a replica is not ready just because the weights are on the GPU.

Adapted from the instructor's Class 6 `router/warmup.py`; see "Changes from hers" below.

## Why a worker that answers can still be cold

vLLM does most of its setup before it reports ready: it loads the weights, sizes the KV cache, compiles the model (cached on disk after the first time) and captures CUDA graphs for common batch sizes. What can be left:

- **Shapes it hasn't run.** The first long prompt, or the first batch of several requests, can be slower than later ones.
- **An empty prefix cache.** The app's system prompt is shared by every request, but the first request has to compute it.
- **Lazy setup** in the engine or the libraries under it, done on first use.

How much is left on our GPU is not known yet; measuring it is the warmup proof (see "The proof on the GPU").

## How it works

1. **Cold.** Every worker starts cold. A warm worker goes cold again after `WARMUP_COLD_AFTER_S` (10 s) without fresh `/metrics` numbers: that is how the gateway notices a restart. A vLLM restart takes far longer than 10 s, and one missed reading (the `/metrics` read times out after 2 s) doesn't count.
2. **Warming.** Once a cold worker has fresh numbers, the gateway sends it the practice set directly: no guard, admission or line, and no tenant is charged. Each practice request streams, so the gateway can time the first token. Both workers warm at the same time.
3. **Rounds.** One round is the practice set (below). Its score is its slowest time to first token. From round 2 on, the worker is warm once a round's score is within 20% of the round before (or within 5 ms, so tiny numbers don't flap). After `WARMUP_MAX_ROUNDS` (5) rounds it is declared warm anyway, and `/stats` shows `settled: false`.
4. **Failure.** If a practice request fails (an error status, an error inside the stream, an answer with no tokens, or taking longer than `WARMUP_TIMEOUT_S`, 30 s, in total), the worker stays cold and is tried again 5 s later. The other requests in its group are cancelled. A worker whose `/metrics` goes quiet while it is warming also stays cold.
5. **Traffic.** `routing.ready()` is the list of workers with fresh numbers that are warm. Routing, admission and the priority line use it. If some worker has numbers but none is warm, admission refuses with `503 warming_up` (Retry-After 5 s), which goes to the fallback when overflow is on. A request already in line when every worker turns cold is dropped at its deadline as `warming_up`.

## The practice set

One round, in order (`practice()`); `max_tokens` is 16 for each, so decode runs a few steps too:

| Group | Requests | What it warms |
|---|---|---|
| 1 | "Say hello." | The smallest request |
| 2 | About 1,350 tokens of text to summarize, starting with the attempt and round number | A large prefill. The numbers at the start stop vLLM's prefix cache from serving it from an earlier round or attempt, which would make the round look settled when the engine isn't |
| 3 | A question with the app's system prompt | Puts the shared system prompt in the prefix cache before the first user. The same every round, on purpose |
| 4 | Four short requests at once | Batch sizes above 1 |

The system prompt is a placeholder (`APP_SYSTEM_PROMPT`) until the RAG app exists; then warmup uses the app's own.

## Decisions

| Decision | Chosen | Not chosen | Why |
|---|---|---|---|
| When is a worker warm? | Time to first token has settled, measured on practice requests | A fixed set of practice requests, or "it answers /metrics" | Her rubric asks whether the replica is actually warm. A fixed set assumes the answer; "answers /metrics" is the "weights are on the GPU" mistake |
| What to measure | Time to first token, the slowest in each round | Total time per request | Time to first token is what an interactive user waits for, and what the assignment asks us to re-quote. The slowest catches the one shape that is still cold |
| Settle rule | Within 20% (or 5 ms) of the round before, at least 2 and at most 5 rounds | Keep going until it stops dropping at all | Measurements always wobble a little; 20% is "no longer dropping much". The cap of 5 stops a noisy worker from never getting traffic, and the flag shows it happened |
| How to notice a restart | 10 s without fresh numbers | vLLM's process start time from `/metrics` | Works on any vLLM version and with the fake workers. A restart quicker than 10 s would be missed, but vLLM can't restart that fast |
| No warm worker | `503 warming_up`, which may overflow | Reuse `503 no_signal` | The dashboards can then tell a cold start from a dead worker. Both mean "we can't serve it right now", so both may go to the fallback |
| Practice requests | Sent directly to the worker | Through the gateway like user requests | They would be refused: the worker isn't warm yet. They also shouldn't use a tenant's budget |

## Changes from hers

Her `router/warmup.py` is a cost model: fixed timings for allocating memory, a dummy forward pass, CUDA graph buckets, the compile cache and a prefix seed, used to compare a "naive" plan with a "fast" one. It never sends a request. Ours:

- sends real practice requests to the real worker and measures them;
- decides "warm" from the measurements settling, not from finishing a plan within a time budget;
- leaves memory, compiling and CUDA graphs to vLLM, which does them before it answers, and warms what is left: shapes and the shared system prompt;
- seeds the prefix by sending it, where hers records it in her KV bus;
- warms both workers at once (her `parallel_slices`).

Her graph-bucket and compile-cache trade-off is about vLLM's startup settings, not the gateway. We measure it on the GPU instead (below).

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `WARMUP` | `1` | `0`, `false`, `no` or `off` (any case) turns warmup off: every worker counts as warm, as before |
| `WARMUP_MAX_ROUNDS` | `5` | Rounds before declaring warm anyway (at least 2) |
| `WARMUP_TIMEOUT_S` | `30` | Time limit for one practice request, start to end |
| `WARMUP_COLD_AFTER_S` | `10` | Seconds without fresh numbers before a warm worker is cold again (at least 5, the staleness limit) |

Startup fails on a bad value, before the tokenizer loads.

`GET /stats` has a `warmup` section: each worker's state (`cold`, `warming`, `warm`), the slowest time to first token in each round of its last attempt, whether it settled, when it was warmed, how many times, and the last error.

## Known gaps

- **Run only against the fake workers.** How much warming real vLLM still needs after it reports ready is unmeasured.
- **The first-chunk timing relies on vLLM sending nothing before the first token.** Confirmed in vLLM's current source (the first chunk goes out with the engine's first output); to check on the version we run. The time also includes opening the connection, which makes round 1 look a little slower. That can only delay "warm", never hurry it.
- **The short requests repeat every round,** so from round 2 the prefix cache serves their prompts. That can only make settling take a round longer.
- **The practice set isn't the app's traffic yet.** The system prompt is a placeholder, and real RAG prompts are longer and more varied.
- **Warm is not the same as ready for full load.** A worker that just turned warm has run only a few requests at a time; the ramp gives it 4 slots, then more while its time to first token holds ([08 Ramp](08-ramp.md)).
- **A gateway restart warms both workers again,** even if they were warm. It costs a few seconds.
- **`/stats` keeps only the last attempt,** and the counts reset when the gateway restarts.

## The proof on the GPU

Planned for the EC2 box, as one logged script:

1. **vLLM's startup,** from its log: time for each phase from start to ready, with an empty compile cache and then a filled one.
2. **The first requests after ready:** time to first token of the first app requests on a freshly restarted worker, with gateway warmup off and then on. This answers whether anything is left to warm.
3. **The warm time to first token,** re-quoted once warmup has settled. This is the number to quote, never one from a cold worker.
4. **A restart under load:** restart worker-1 while app traffic runs, and show that every request goes to worker-0 (or the fallback) until worker-1 is warm, and how long that takes.
5. **Optional:** capture fewer CUDA graph sizes (her naive versus fast plan): faster startup, possibly slower decode for batch sizes without a graph.

If vLLM's own startup turns out to cover almost everything, the result is "little was left, and here is the number". That still answers Part 6.

## Tests

`tests/test_warmup.py`:
- **The rule:** the 20% and 5 ms settle rule; warm after settling (round 3 when times drop then hold, round 2 when already steady); warm but flagged after the maximum rounds; a failed practice request keeping the worker cold with a retry time.
- **The practice set:** its four groups, the long prompt's size, the system prompt, the long prompt changing each round and attempt while the system prompt doesn't.
- **Cold and warm:** warming starts only with fresh numbers and after the retry time; a 3 s gap keeps a worker warm, 10 s makes it cold, and it warms again when it returns; off means every worker is warm; `ready()` is fresh and warm.
- **Timing:** the clock stops at the first chunk while the rest of the answer is still read; a cold first request on the fake worker is slower; an error status, an empty answer and an error inside the stream all fail; the time limit covers the whole request.
- **Failures while warming:** one failing request cancels the rest of its group; a worker that goes quiet while warming stays cold; stopping the gateway cancels warming.
- **The gateway:** a cold worker gets no user traffic; no warm worker gives `503 warming_up` with `Retry-After: 5`, shown in `/stats`; `warming_up` goes to the fallback; a request in line when workers turn cold is dropped as `warming_up`.
- **Settings:** defaults, overrides and bad values.

A check that broke each rule in turn failed a test every time: no `warming_up` rule, routing ignoring warm, the line's drop reason, the minimum rounds, never going cold, no retry wait, starting warm, `warming_up` not leaving, ignoring an error inside the stream, no total time limit, ignoring a worker gone quiet while warming, stopping the clock at the last chunk instead of the first, no round number on the long prompt, and not cancelling the rest of a group.

## A live run

On the Mac: two fake workers whose first 7 requests (one round) each take 0.3 s longer (`MOCK_COLD_REQUESTS=7 MOCK_COLD_S=0.3`), and the gateway with default settings. Slowest time to first token per round, from the final code:

- Both workers settled at round 3: worker-0 314, 13, 10 ms; worker-1 316, 11, 8 ms. Warmup was already done when the first request arrived 1.3 s after the gateway was up, so it got a 200.
- Worker-1 stopped: 10 s later it went cold, and requests went only to worker-0.
- Worker-1 restarted (a new process, so cold again): warmed again at 312, 7, 6 ms (`times_warmed` 2). Of the next 10 requests, 4 went to worker-1 and 6 to worker-0.

Earlier runs of the same script, before the review fixes: in one, the 1.3 s request arrived while both workers were still warming and got `503 warming_up`; in another, the restarted worker needed 4 rounds (313, 13, 7, 7 ms), because 13 to 7 ms was more than both 20% and 5 ms.
