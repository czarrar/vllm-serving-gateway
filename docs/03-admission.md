# 03 Admission

`control/admission.py`. Two halves: `admit()` checks the request itself as it arrives, and `check_worker()` checks one worker's load each time the priority queue is about to send a request there ([05 Priority queue](05-priority-queue.md)).

Adapted from the instructor's Class 6 `gateway/signals.py` (`should_shed()`, `estimate_total()`, `SHED_HTTP`) and `gateway/admission.py` (`Gateway.handle()`): same rules, order, thresholds and status codes, with the changes listed below.

## Rules, in order

The first rule that fails decides.

**On arrival** (`admit()`). These refuse the request at once:

| # | Reason | Status | Retry-After | Fires when |
|---|---|---|---|---|
| 1 | `too_long_for_model` | 400 | none | prompt tokens + `max_tokens` > 2,048 (TinyLlama's window) |
| 2 | `tenant_tokens` | 429 | 2 s | the tenant has fewer tokens left than prompt + `max_tokens` |
| 3 | `no_signal` | 503 | 1 s | no worker has numbers under 5 s old |
| 4 | `warming_up` | 503 | 5 s | some worker has numbers, but none is warm yet ([07 Warmup](07-warmup.md)) |

**Before sending to a worker** (`check_worker()`, used by routing and the priority queue). A failure here doesn't refuse the request; it waits in line, and that worker is skipped for now:

| # | Reason | Fires when |
|---|---|---|
| 5 | `no_signal` | the worker's numbers are missing or over 5 s old |
| 6 | `kv_pressure` | the worker's KV cache is over 90% full |
| 7 | `queue_depth` | more than 8 requests wait inside the worker's vLLM |
| 8 | `no_headroom` | free KV tokens < prompt + `max_tokens` |
| 9 | `deadline_unmeetable` | estimated time to finish > time left before the request's deadline |

What the client finally sees if no worker frees up is the line's answer: `503 queue_timeout`, `503 queue_full`, `503 no_signal`, `503 warming_up`, or `429 deadline_unmeetable` ([05 Priority queue](05-priority-queue.md#ways-out-of-the-line)). The reasons and their status codes all live in `SHED_HTTP`.

**KV cache**: the GPU memory where vLLM keeps each token's attention keys and values while a request runs. Every prompt and output token takes space there, so it limits how many requests a worker can hold. **Headroom** is the free part.

**Tenant budget.** Each tenant has a token bucket of 10,000 tokens that refills continuously (about 167 per second). An admitted request costs prompt tokens + `max_tokens`, the most KV it can hold, and gets it back (`refund()`) if it leaves the line without reaching a worker. The tenant comes from the `X-Tenant` header. Requests without it all share one `default` budget.

**Time estimate** (`estimate_seconds()`): waiting requests × 0.2 s + prompt tokens ÷ 4,000 per second + `max_tokens` × 8 ms. All three speeds are her placeholders, to be replaced with numbers measured on our GPU.

**Worker numbers** are the worker's last `/metrics` reading: KV usage, waiting and running. Free KV is (1 − usage) × `KV_CAPACITY_TOKENS`.

## Decisions

| Decision | Chosen | Not chosen | Why |
|---|---|---|---|
| What to check | The worker the request would go to | Her fleet-wide check (highest KV, total waiting, summed headroom) | A request runs on one worker. A fleet total can say "plenty of room" while the chosen worker is full. |
| Busy worker | Wait in line | Refuse at once with 503 (before the queue existed) | Busy is usually over in a second or two. Waiting until the request's deadline, then `queue_timeout`, turns a burst into delay instead of errors. |
| Counting tokens | TinyLlama's tokenizer and chat template at the gateway (`control/tokens.py`) | Her characters ÷ 4 estimate | KV use is in tokens. The template adds role markers the character count misses (a system + user example is 35 tokens). Falls back to characters ÷ 4 if the tokenizer can't load. |
| Cost of a request | Prompt + `max_tokens` | Prompt only | That's the most KV the request can hold before it finishes. Charging less would let a tenant hold more KV than its budget. |
| When to charge | On joining the line, refunded if never sent | Hers: on arrival, before the worker rules, no refund | A request that never reached a worker did no work, so it shouldn't use up the tenant's budget. |
| Free KV | Tokens the cache holds × free fraction | Hers: free fraction × `max_model_len` | Hers measures headroom in units of one context window, not the cache's real size. |
| New first rule | `too_long_for_model` | Let vLLM reject it | vLLM would refuse it anyway. Catching it here saves the trip to the worker and the tenant's budget, and gives a clear reason. |
| 429 vs 503 | 429 = you asked for too much; 503 = we are busy | One code for all | The client should act differently: slow down, or retry soon. Only 503s (and `502 worker_unreachable`) go to overflow ([06](06-overflow.md)). |
| Error body | Our reason code as `type` | Her OpenAI error class (`rate_limit_error`, `server_is_overloaded`) | One field tells you exactly which rule fired, the same as the guard. |

## Known gaps

- **Two rules can't fire with today's settings.** The slowest request that gets past rule 7 (`queue_depth`) is estimated at about 6.1 s (8 waiting × 0.2 s + 1,536 ÷ 4,000 + 512 × 8 ms; prompt + `max_tokens` can't exceed 2,048), under even the 10 s interactive budget, so `deadline_unmeetable` never refuses a request outright. (As a worker rule it does hold back a request whose time is nearly up; the line then drops it as `queue_timeout`.) And with 100,000 KV tokens, a worker under 90% full has about 10,000 free, more than any request needs (2,048 at most), so `no_headroom` never fires either; it can only fire on a worker that holds fewer than about 20,480 tokens. The tests reach both by setting their inputs directly. They start to matter once the speeds are measured, the timeout comes from the request, or a worker's KV cache is small (for example, two workers sharing one GPU).
- **`KV_CAPACITY_TOKENS` is a placeholder** (100,000). The real number comes from vLLM's startup log ("GPU KV cache size: ... tokens").
- **Numbers are up to a second old.** Requests sent since the last reading aren't counted, so a burst between readings can all pass the KV, queue and headroom rules on one worker. The queue's slot cap (16 per worker) now bounds how big that burst can be.
- **The tenant is trusted as sent.** Nothing checks who is asking.
- **Budgets live in memory.** They reset when the gateway restarts, and two gateways wouldn't share them.
- **The 512 default shortens the usable prompt.** Every request has `max_tokens` of at most 512, so a prompt over 1,536 tokens (about 6,000 characters) gets `too_long_for_model` unless the client asks for fewer output tokens. That usually fires before the guard's 8,000-character limit.

## Tests

`tests/test_admission.py`: one test per rule (request rules through `admit()`, worker rules through `check_worker()`), budget refill and refund, other tenants unaffected, a refused request not charged, and the tenant rule coming before `no_signal`. `tests/test_gateway.py`, `test_over_budget_is_429_with_retry_after_and_never_reaches_worker`: the same through the gateway. `tests/test_tokens.py`: chat-template counting and the fallback.
