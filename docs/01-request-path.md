# 01 Request path

What happens to one `POST /v1/chat/completions`, in order. All of it is in `control/gateway.py`, `chat_completions()`, which calls the other modules.

| Step | Code | What it does | Can reject with |
|---|---|---|---|
| 1 | `chat_completions()` | Parses the body | `400 bad_json` if it isn't a JSON object |
| 2 | `guard.inspect()` | Checks the request's shape and size; allows one answer; fills in or caps the output limit as `max_tokens` | `400`, seven reasons ([02 Guard](02-guard.md)) |
| 3 | `count_tokens()` (from `tokens.load_counter()`) | Counts prompt tokens with the model's chat template, as vLLM does (not yet checked against the count vLLM reports) | nothing |
| 4 | `admission.admit()` | The request's own rules: fits the model, tenant has budget, some worker has fresh numbers, and one of those is warm. Charges the tenant ([03 Admission](03-admission.md)) | `400 too_long_for_model`, `429 tenant_tokens`, `503 no_signal`, `503 warming_up` |
| 5 | `scheduler.submit()`, `wait()` | Joins the priority line and waits until a worker can take it. For each waiting request, most urgent first, `routing.pick()` chooses a warm worker with a free slot ([04 Routing](04-routing.md)) and `admission.check_worker()` checks its load ([05 Priority queue](05-priority-queue.md)) | `503 queue_full`, `queue_timeout`, `no_signal`, `warming_up`; `429 deadline_unmeetable` |
| 6 | `forward()` | Sends the request to the worker. Returns the worker's status and body (content-type kept, other headers dropped), plus `X-Worker` (which worker) and `X-Queue-Ms` (time in line). Afterwards `scheduler.release()` frees the worker's slot | `502`/`504` if the worker fails; these also carry both headers, unless a `502 worker_unreachable` went to the fallback (then only `X-Queue-Ms`) |
| 7 | `overflow_or()` | When the gateway refuses for load (the 503s above, or `502 worker_unreachable`) and overflow is on, sends the request to the fallback model instead. Interactive requests also leave the line after 2 s, if overflow can take them (`Scheduler.wait()`). Every answer carries `X-Via: local` or `overflow` ([06 Overflow](06-overflow.md)) | the local refusal, if overflow is off, over its caps, or fails |
| 8 | `chat_completions()` | Counts the answer once in `/metrics`, by the stage the request reached (guard, admit, queue, worker), its reason, status, priority and worker ([09 Metrics](09-metrics.md)). Every refusal we make carries its reason in `X-Reason` | nothing |

Outside the request:

- **At startup** (`lifespan()`): read the `OVERFLOW_*`, `WARMUP_*` and `RAMP_*` settings first, then create the shared HTTP client (600 s read timeout, 30 s connect), load the tokenizer once, create the tenant budgets, build the worker list from `WORKER_URLS`, create the priority line and the overflow client, and start the `/metrics` poller (with its own HTTP client), the line's re-check, warmup (with its own HTTP client) and the ramp, and create the `/metrics` counters. Startup fails if `WORKER_URLS` is empty, or if an `OVERFLOW_*`, `WARMUP_*` or `RAMP_*` setting is invalid (for example `OVERFLOW_BASE_URL` without `OVERFLOW_MODEL`; see [06 Overflow](06-overflow.md#spend-limits)).
- **About every second** (`routing.poll()`): read each worker's `/metrics` into its `WorkerState`.
- **Every 50 ms** (`Scheduler.run()`): check the line again, so deadlines and new readings take effect when no request arrives or finishes.
- **Every 0.5 s** (`Warmup.run()`): start warming any cold worker that has fresh numbers, and mark a warm worker cold after 10 s without them ([07 Warmup](07-warmup.md)).
- **Every second** (`Ramp.run()`): cut a worker that has been away over 5 s back to 4 slots, and once it is ready, double them each step while its time to first token holds ([08 Ramp](08-ramp.md)).

## Why this order

- **Cheapest checks first.** The guard needs nothing but the request. Token counting needs the tokenizer but no network. The worker rules need worker numbers (headroom is free KV cache, see [03 Admission](03-admission.md)). A bad request is refused before any of the later work happens.
- **Request rules at the door, worker rules in the line.** Whether the request fits the model or the tenant's budget doesn't change by waiting, so those refuse at once. Whether a worker has room does change, so a busy worker makes the request wait instead of failing.
- **Pick the worker when sending, not on arrival.** The worker rules (KV pressure, vLLM's queue, headroom, time to finish) are about one worker, so the line picks and checks a worker at the moment it would send. The instructor's Class 6 gateway checks the fleet as a whole instead; ours checks the worker the request will actually go to.
- **The tenant rule runs before `no_signal` and `warming_up`.** An over-budget tenant gets `429 tenant_tokens` even when no worker can be seen, so it learns the problem is its own usage.
- **Charged on joining, refunded if never sent.** A request that leaves the line without reaching a worker gets its tokens back.

## Status codes

- **400**: the request itself is wrong; retrying won't help.
- **429**: you asked for too much (over your budget, or a request that couldn't finish within its class's budget even on an idle worker). Slow down.
- **503**: we are too busy right now (line full, waited too long, or no worker numbers). Retry after `Retry-After` seconds. When overflow is on, these go to the fallback model instead ([06 Overflow](06-overflow.md)).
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
