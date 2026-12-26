# 01 Request path

What happens to one `POST /v1/chat/completions`, in order. All of it is in `control/gateway.py`, `chat_completions()`, which calls the other modules.

| Step | Code | What it does | Can reject with |
|---|---|---|---|
| 1 | `chat_completions()` | Parses the body | `400 bad_json` if it isn't a JSON object |
| 2 | `guard.inspect()` | Checks the request's shape and size; fills in or caps `max_tokens` | `400`, six reasons ([02 Guard](02-guard.md)) |
| 3 | `count_tokens()` (from `tokens.load_counter()`) | Counts prompt tokens with the model's chat template, as vLLM does (not yet checked against the count vLLM reports) | nothing |
| 4 | `routing.pick()` | Chooses the least-loaded worker with fresh numbers ([04 Routing](04-routing.md)) | nothing itself; returns no worker if none has fresh numbers |
| 5 | `admission.admit()` | Tenant budget, then the picked worker's load ([03 Admission](03-admission.md)) | `400`, `429` or `503`, seven reasons |
| 6 | `forward()` | Sends the request to the worker. Returns the worker's status and body (content-type kept, other headers dropped), plus an `X-Worker` header naming the worker | `502`/`504` if the worker fails; these also carry `X-Worker` |

Two things run outside the request:

- **At startup** (`lifespan()`): create the shared HTTP client (600 s read timeout, 30 s connect), load the tokenizer once, create the tenant budgets, build the worker list from `WORKER_URLS`, and start the `/metrics` poller with its own HTTP client. Startup fails if `WORKER_URLS` is empty.
- **About every second** (`routing.poll()`): read each worker's `/metrics` into its `WorkerState`.

## Why this order

- **Cheapest checks first.** The guard needs nothing but the request. Token counting needs the tokenizer but no network. Routing and admission need worker numbers (headroom is free KV cache, see [03 Admission](03-admission.md)). A bad request is refused before any of the later work happens.
- **Route before admit.** Admission's worker rules (KV pressure, queue, headroom, deadline) are about one worker, so the gateway has to know which one first. The instructor's Class 6 gateway checks the fleet as a whole instead; ours checks the worker the request will actually go to.
- **The tenant rule runs before the worker rules**, even though both are in `admit()`. An over-budget tenant gets `429 tenant_tokens` even when every worker is busy, so it learns the problem is its own usage.
- **Nothing is charged until admitted.** A request shed by a worker rule doesn't use up the tenant's budget.

## Status codes

- **400**: the request itself is wrong; retrying won't help.
- **429**: you asked for too much (over your budget, or a request that can't finish in time). Slow down.
- **503**: we are too busy right now. Retry after `Retry-After` seconds. Later, only 503s will be sent to the overflow model.
- **502/504**: the worker failed after we sent the request.

## Errors from the worker

| Worker problem | Answer | Worker taken out of routing? |
|---|---|---|
| Refuses the connection | `502 worker_unreachable` | Yes, until its next good `/metrics` read |
| Doesn't accept a connection in 30 s | `504 worker_timeout` | Yes, same |
| Accepts, but doesn't answer in 600 s | `504 worker_timeout` | No |
| Drops the connection mid-answer | `502 worker_error` | No |
| Answers with its own error status | Its status and body passed through | No |

## Run it

See the main [README](../README.md) for the tests and a live run with two fake workers on the Mac.
