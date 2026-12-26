# Design

A gateway in front of two vLLM workers serving TinyLlama 1.1B. It refuses bad requests, refuses work it can't take right now, and sends the rest to the less-loaded worker. This page is the summary; [`docs/`](docs/README.md) has a page per component with every rule, decision and known gap.

**Status (Dec 26, 2026):** guard, admission and routing are built and tested (58 tests) against fake workers on a Mac. Not built yet: priority queue, overflow (sending requests we'd shed to a second, fallback model), warmup, monitoring, the RAG app that drives traffic, and the second worker on EC2. Nothing has run against real vLLM through this gateway yet.

## Request path

```
client → guard → count tokens → pick worker → admission → worker-0 or worker-1
                                     ↑
                    /metrics from each worker, every second
```

Details: [01 Request path](docs/01-request-path.md).

## Main decisions

| Area | Decision | Why | Page |
|---|---|---|---|
| Guard | Length in characters (8,000), `max_tokens` capped at 512 | Free to check before any tokenizing; bounds each request's use of the KV cache (the GPU memory that holds every token of a running request) | [02](docs/02-guard.md) |
| Admission | Check the worker the request will go to, not the fleet total | A request runs on one worker; a fleet total can hide a full worker | [03](docs/03-admission.md) |
| Admission | Count tokens with TinyLlama's tokenizer and chat template | KV is used per token, including the template's role markers | [03](docs/03-admission.md) |
| Admission | Per-tenant budget of 10,000 tokens a minute, charged only when admitted | One tenant can't take every worker; shed requests did no work | [03](docs/03-admission.md) |
| Admission | 429 means "you asked too much", 503 means "we're busy" | The client should slow down in one case and retry in the other; only 503s will overflow | [03](docs/03-admission.md) |
| Routing | Least-loaded, using the instructor's load score | Her power of two choices equals least-loaded with two workers. Its other benefit, stopping several routers from piling onto the same worker, doesn't apply: we run one | [04](docs/04-routing.md) |
| Routing | Count our own in-flight requests between `/metrics` readings | Load numbers are up to a second old | [04](docs/04-routing.md) |
| Routing | A worker with no fresh numbers gets no traffic | Unknown load is treated as unsafe, not idle | [04](docs/04-routing.md) |

## The instructor's questions, so far

From the final project instructions, Part 8. Answers cover what exists today.

| Question | Answer today |
|---|---|
| What dies at guardrails vs admit vs place vs queue? | **Guardrails** (`control/guard.py`): malformed or oversized requests, 400. **Admit** (`control/admission.py`): too long for the model (400), tenant over budget or can't finish in 30 s (429), worker load unknown, KV cache over 90%, more than 8 waiting, or not enough free KV (503). **Place** (`control/routing.py`): never refuses; it skips a worker that fails a rule when the other can take the request. **Queue**: not built yet. |
| Where do you protect KV? | Three places: the guard caps `max_tokens` at 512; admission refuses prompt + `max_tokens` over 2,048, a worker over 90% full, and a request that needs more free KV than the worker has; routing prefers the worker with less KV in use. |
| Where do you prioritize interactive traffic? | Only through per-tenant budgets so far: a batch tenant that uses up its budget gets 429 while an interactive tenant still gets through. The priority queue will add real priority. |
| What limited concurrency on this GPU? | Not measured yet. |
| Which limiter do you expect to hit first? (Part 1) | To decide before the load test. |
| Where are the app's tokens shared vs unique? | Not measured yet; needs the RAG app. Decides whether prefix-aware routing is worth it. |
| Where do you hop? | Nowhere yet. |
| Four production alerts, which pool to scale, what changes at 10x | Not yet. |

## Known gaps that matter most

- Two admission rules (`deadline_unmeetable`, `no_headroom`) can't fire with today's placeholder speeds and KV size. See [03 Admission, Known gaps](docs/03-admission.md#known-gaps).
- `KV_CAPACITY_TOKENS` and the three speeds in the time estimate are placeholders until measured on the GPU.
- Load numbers can be a second old, so a burst can pass admission on one worker. See [04 Routing, Known gaps](docs/04-routing.md#known-gaps).

## Credit

Adapted from the instructor's [jigglypuff-code](https://github.com/goabiaryan/jigglypuff-code): Class 5 at `2576ad3` and Class 6 at `1b1284a`. Each docs page names the function each piece came from and what changed.
