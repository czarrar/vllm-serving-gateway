# Design

A gateway in front of two vLLM workers serving TinyLlama 1.1B. It refuses bad requests, holds the rest in a priority line until a worker can take them, and sends each to the less-loaded worker. When it is too busy, it can send a request to a fallback model instead. This page is the summary; [`docs/`](docs/README.md) has a page per component with every rule, decision and known gap.

**Status (Dec 27, 2026):** guard, admission, routing, the priority queue, overflow, warmup, the ramp, monitoring (the gateway's `/metrics`, Prometheus, four Grafana dashboards) and alerts (four pages, one ticket) are built and tested (230 tests) against fake workers and a fake fallback on a Mac. Not built yet: the RAG app that drives traffic, and the second worker on EC2. Nothing has run against real vLLM or a real fallback through this gateway yet.

## Request path

```
client → guard → count tokens → admission → priority line → pick worker → worker-0 or worker-1
                                     │              │     ↑                       │
                                     │              │     /metrics, every second  │
                                     └──── 503 ─────┴─────────── 502 unreachable ─┴──→ fallback model
```

Details: [01 Request path](docs/01-request-path.md).

## Main decisions

| Area | Decision | Why | Page |
|---|---|---|---|
| Guard | Length in characters (8,000), output limit (`max_tokens` or `max_completion_tokens`) capped at 512, one answer per request | Free to check before any tokenizing; bounds each request's use of the KV cache (the GPU memory that holds every token of a running request) | [02](docs/02-guard.md) |
| Guard | When both `max_tokens` and `max_completion_tokens` are sent, `max_completion_tokens` wins; the worker gets only `max_tokens` | vLLM obeys `max_completion_tokens`, so capping only `max_tokens` let a client get past the cap, and admission counted the wrong KV | [02](docs/02-guard.md) |
| Guard | Refuse `n` above 1 (`400 n_not_supported`) | Each extra answer holds its own KV, which admission doesn't count; the app needs one answer | [02](docs/02-guard.md) |
| Admission | Check the worker the request will go to, not the fleet total | A request runs on one worker; a fleet total can hide a full worker | [03](docs/03-admission.md) |
| Admission | Count tokens with TinyLlama's tokenizer and chat template | KV is used per token, including the template's role markers | [03](docs/03-admission.md) |
| Admission | Per-tenant budget of 10,000 tokens a minute, charged only when admitted | One tenant can't take every worker; shed requests did no work | [03](docs/03-admission.md) |
| Admission | 429 means "you asked too much", 503 means "we're busy" | The client should slow down in one case and retry in the other; only 503s (and `502 worker_unreachable`) overflow | [03](docs/03-admission.md) |
| Routing | Least-loaded, using the instructor's load score | Her power of two choices equals least-loaded with two workers. Its other benefit, stopping several routers from piling onto the same worker, doesn't apply: we run one | [04](docs/04-routing.md) |
| Routing | Count our own in-flight requests between `/metrics` readings | Load numbers are up to a second old | [04](docs/04-routing.md) |
| Routing | A worker with no fresh numbers gets no traffic | Unknown load is treated as unsafe, not idle | [04](docs/04-routing.md) |
| Routing | Near ties (within 0.01) go to a random worker | Gaps that small are noise in a second-old reading | [04](docs/04-routing.md) |
| Queue | Wait in the gateway, at most 16 requests per worker in vLLM | vLLM's own queue is first come, first served, so our order would be lost | [05](docs/05-priority-queue.md) |
| Queue | Earliest deadline first: 10 s budget for interactive tenants, 30 s for batch | One rule gives priority and aging; batch can't starve | [05](docs/05-priority-queue.md) |
| Queue | Drop a request once no worker can finish it in time (`503 queue_timeout`) | Stops the overload domino: workers only get requests that can still succeed | [05](docs/05-priority-queue.md) |
| Queue | A large request that doesn't fit can be passed 3 times, then holds the line | Small requests aren't stuck behind it, and it isn't starved | [05](docs/05-priority-queue.md) |
| Overflow | 503s and `502 worker_unreachable` go to the fallback; 429s, 400s and failures after connecting stay | Resending a request a worker may have run could answer it twice; a 429 would let a tenant skip its budget | [06](docs/06-overflow.md) |
| Overflow | Interactive requests leave the line after 2 s; batch only on the line's drop | Waiting for the drop would use most of the 10 s budget first | [06](docs/06-overflow.md) |
| Overflow | 64 output tokens, 20 calls in total, 10 a minute, pause 30 s after 3 failures in a row | Bounds spend on a paid fallback, and a down fallback doesn't slow every refusal | [06](docs/06-overflow.md) |
| Warmup | A worker gets traffic only once its time to first token on practice requests has settled (within 20% of the round before, 2 to 5 rounds) | "Ready" from vLLM means the weights are loaded, not that the first requests are fast | [07](docs/07-warmup.md) |
| Warmup | A warm worker is cold again after 10 s without fresh numbers, and warmed again when it returns | That is how a restart shows up, on any vLLM version; one missed reading doesn't count | [07](docs/07-warmup.md) |
| Warmup | No warm worker: `503 warming_up`, which may overflow | Dashboards can tell a cold start from a dead worker | [07](docs/07-warmup.md) |
| Ramp | A worker that comes back gets 4 slots, doubled each 10 s step while its time to first token stays within 1.5x (or 50 ms) of its numbers at 4, halved if worse | A just-warm worker has run only a few small requests at a time; slamming it with 16 makes the most urgent requests in line pay for anything still slow | [08](docs/08-ramp.md) |
| Ramp | Read p95 and the mean from vLLM's time-to-first-token histogram; "worse" only when both fail; decide only on steps where every slot was in use | The gateway doesn't stream, so vLLM is where first tokens are seen. p95 from coarse buckets can jump at a bucket edge; the mean is exact. A limit nobody reached shows nothing | [08](docs/08-ramp.md) |
| Ramp | After 8 decisions without reaching 16, stop at the most slots whose latest decision held, flagged `capped` | Going full right after a "worse" step would be the slam the ramp prevents; the flag is for an alert | [08](docs/08-ramp.md) |
| Ramp | Cut to 4 slots while a worker is away (over 5 s), not when it returns | The line sends to a worker the moment warmup marks it warm, before the ramp looks | [08](docs/08-ramp.md) |
| Metrics | Count every answer once, labelled by the stage it reached (guard, admit, queue, worker), its reason, status, priority and worker | One counter answers what dies where and why, and refusals and successes add up to the total; an overflow answer keeps the reason it replaced | [09](docs/09-metrics.md) |
| Metrics | No tenant label | The tenant comes from a client header, so a client could make unlimited series; budget refusals still show as `tenant_tokens` | [09](docs/09-metrics.md) |
| Metrics | Read the line, workers, warmup and ramp at scrape time; scrape vLLM directly | No second copy of any number that could drift from what the gateway uses | [09](docs/09-metrics.md) |
| Alerts | Page on two symptoms for interactive users (refused, slow) and two broken parts (gateway, worker); a capped ramp is a ticket | A page should mean users are hurt and say where to look; KV, preemptions and overflow are causes that show up in the two symptoms. Batch refusals never page: shedding batch is the design | [10](docs/10-alerts.md) |

## The instructor's questions, so far

From the final project instructions, Part 8. Answers cover what exists today. Each refusal below is counted in `gateway_answers_total{stage, reason}` on the gateway's `/metrics`, and shown on the Gateway dashboard ([09](docs/09-metrics.md)).

| Question | Answer today |
|---|---|
| What dies at guardrails vs admit vs place vs queue? | **Guardrails** (`control/guard.py`): malformed or oversized requests, 400. **Admit** (`control/admission.py`, `admit()`): too long for the model (400), tenant over budget (429), no worker numbers (503), no warm worker (503). **Place** (`control/routing.py`): never refuses; it skips a worker that fails a rule (KV over 90%, more than 8 waiting in vLLM, not enough free KV, can't finish in time) and, if none passes, the request keeps waiting. **Queue** (`control/scheduler.py`): line full (503 `queue_full`), no worker could finish it before its deadline (503 `queue_timeout`), or it could never fit its budget (429 `deadline_unmeetable`). **Overflow** (`control/overflow.py`): when it is on and under its caps, the gateway's 503s above and `502 worker_unreachable` go to the fallback model instead of failing. |
| Where do you protect KV? | Four places: the guard caps the output limit at 512 and allows one answer per request; admission refuses prompt + `max_tokens` over 2,048; the line won't send to a worker over 90% full or without enough free KV for the request; routing prefers the worker with less KV in use. |
| Where do you prioritize interactive traffic? | In the queue (`control/scheduler.py`): interactive tenants get a 10 s deadline and batch 30 s, the line is earliest deadline first, and when the line is full an interactive request pushes out the newest batch one. Per-tenant budgets also stop one tenant using every worker. The spread shows in `gateway_queue_seconds` by priority (Router and queue dashboard). |
| What limited concurrency on this GPU? | Not measured yet. |
| Which limiter do you expect to hit first? (Part 1) | To decide before the load test. |
| After a worker returns: slam it at 100% or ramp while p99 holds? (Part 5) | Ramp (`control/ramp.py`): 4 slots, then 8, then 16, each step about 10 s, doubling while its time to first token holds (p95 or mean within 1.5x, or 50 ms, of its numbers at 4) and halving when it doesn't. p95, because a 10 s step has too few first tokens for p99 to be more than the single slowest one. Run only on fake workers so far ([08](docs/08-ramp.md#a-live-run)). |
| Is the replica actually warm? (Part 6) | We don't hop KV (each request runs on one worker), so this is about a worker that starts or restarts. It is warm only once `control/warmup.py` says so: its time to first token on practice requests (short, long, the system prompt, four at once) has settled. Until then it gets no traffic. The GPU numbers, cold versus warm, are still to measure ([07](docs/07-warmup.md#the-proof-on-the-gpu)). |
| Where are the app's tokens shared vs unique? | Not measured yet; needs the RAG app. Decides whether prefix-aware routing is worth it. |
| Where do you hop? | Nowhere yet. |
| Four production alerts? | `monitoring/alerts.yml`: `GatewayDown` (1 min), `WorkerNotReady` per worker (5 min), `InteractiveRefused` (over 5% of interactive answers refused for capacity, 2 min), `InteractiveSlow` (interactive p95 over 8 s against a 10 s budget, 5 min); plus a ticket, `RampCapped`. No alert on batch refusals ([10](docs/10-alerts.md)). |
| Which pool to scale, what changes at 10x | Not yet. |

## Known gaps that matter most

- Two admission rules (`deadline_unmeetable`, `no_headroom`) can't fire with today's placeholder speeds and KV size. See [03 Admission, Known gaps](docs/03-admission.md#known-gaps).
- `KV_CAPACITY_TOKENS` and the three speeds in the time estimate are placeholders until measured on the GPU.
- Load numbers can be a second old, so a burst can pass admission on one worker; the queue's 16-per-worker cap bounds it. See [04 Routing, Known gaps](docs/04-routing.md#known-gaps).
- The queue's time-left drop trusts the placeholder time estimate, and its slot cap (16) is untuned. See [05 Priority queue, Known gaps](docs/05-priority-queue.md#known-gaps).
- Warmup has only run against fake workers; how much warming real vLLM needs after it reports ready is unmeasured. See [07 Warmup, Known gaps](docs/07-warmup.md#known-gaps).
- The ramp's 1.5x and 50 ms are guesses until we see real vLLM at 4, 8 and 16 requests, and vLLM's wide buckets above 100 ms blur p95. Once a worker is at full slots, only a restart is watched for, not its speed. See [08 Ramp, Known gaps](docs/08-ramp.md#known-gaps).
- Monitoring has only run against the fake workers, so most of the vLLM dashboard is empty. The alerts' thresholds (5%, 8 s, 5 minutes for a restart) come from the code's budgets, not measured traffic, and nothing sends them anywhere. See [09 Metrics, Known gaps](docs/09-metrics.md#known-gaps) and [10 Alerts, Known gaps](docs/10-alerts.md#known-gaps).
- Overflow has only run against a fake fallback; Amazon Bedrock (gpt-oss-20b) is the planned real one. Its caps are for the whole gateway, so one tenant can use them all. See [06 Overflow, Known gaps](docs/06-overflow.md#known-gaps).

## Credit

Adapted from the instructor's [jigglypuff-code](https://github.com/goabiaryan/jigglypuff-code): Class 5 at `2576ad3`, and Classes 6 and 7 at `1b1284a`. Each docs page names the function each piece came from and what changed.
