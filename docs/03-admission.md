# 03 Admission

`control/admission.py`, `admit()`. Decides whether we can take this request right now. It runs after the router has picked a worker, and checks that worker.

Adapted from the instructor's Class 6 `gateway/signals.py` (`should_shed()`, `estimate_total()`, `SHED_HTTP`) and `gateway/admission.py` (`Gateway.handle()`): same rules, order, thresholds and status codes, with the changes listed below.

## Rules, in order

The first rule that fails decides. Rules 3 to 7 are `check_worker()`, which the router also uses.

| # | Reason | Status | Retry-After | Fires when |
|---|---|---|---|---|
| 1 | `too_long_for_model` | 400 | none | prompt tokens + `max_tokens` > 2,048 (TinyLlama's window) |
| 2 | `tenant_tokens` | 429 | 2 s | the tenant has fewer tokens left than prompt + `max_tokens` |
| 3 | `no_signal` | 503 | 1 s | no worker has numbers, or the picked worker's are over 5 s old |
| 4 | `kv_pressure` | 503 | 5 s | the worker's KV cache is over 90% full |
| 5 | `queue_depth` | 503 | 5 s | more than 8 requests wait inside the worker's vLLM |
| 6 | `no_headroom` | 503 | 5 s | free KV tokens < prompt + `max_tokens` |
| 7 | `deadline_unmeetable` | 429 | none | estimated time to finish > 30 s |

**KV cache**: the GPU memory where vLLM keeps each token's attention keys and values while a request runs. Every prompt and output token takes space there, so it limits how many requests a worker can hold. **Headroom** is the free part.

**Tenant budget.** Each tenant has a token bucket of 10,000 tokens that refills continuously (about 167 per second). An admitted request costs prompt tokens + `max_tokens`, the most KV it can hold. The tenant comes from the `X-Tenant` header. Requests without it all share one `default` budget.

**Time estimate** (`estimate_seconds()`): waiting requests × 0.2 s + prompt tokens ÷ 4,000 per second + `max_tokens` × 8 ms. All three speeds are her placeholders, to be replaced with numbers measured on our GPU.

**Worker numbers** are the picked worker's last `/metrics` reading: KV usage, waiting and running. Free KV is (1 − usage) × `KV_CAPACITY_TOKENS`.

## Decisions

| Decision | Chosen | Not chosen | Why |
|---|---|---|---|
| What to check | The worker the router picked | Her fleet-wide check (highest KV, total waiting, summed headroom) | A request runs on one worker. A fleet total can say "plenty of room" while the chosen worker is full. |
| Counting tokens | TinyLlama's tokenizer and chat template at the gateway (`control/tokens.py`) | Her characters ÷ 4 estimate | KV use is in tokens. The template adds role markers the character count misses (a system + user example is 35 tokens). Falls back to characters ÷ 4 if the tokenizer can't load. |
| Cost of a request | Prompt + `max_tokens` | Prompt only | That's the most KV the request can hold before it finishes. Charging less would let a tenant hold more KV than its budget. |
| When to charge | Only when admitted | Hers: before the worker rules | A request we shed did no work, so it shouldn't use up the tenant's budget. |
| Free KV | Tokens the cache holds × free fraction | Hers: free fraction × `max_model_len` | Hers measures headroom in units of one context window, not the cache's real size. |
| New first rule | `too_long_for_model` | Let vLLM reject it | vLLM would refuse it anyway. Catching it here saves the trip to the worker and the tenant's budget, and gives a clear reason. |
| 429 vs 503 | 429 = you asked for too much; 503 = we are busy | One code for all | The client should act differently: slow down, or retry soon. Only 503s will go to overflow. |
| Error body | Our reason code as `type` | Her OpenAI error class (`rate_limit_error`, `server_is_overloaded`) | One field tells you exactly which rule fired, the same as the guard. |

## Known gaps

- **Two rules can't fire with today's settings.** The slowest request that gets past rule 5 is estimated at about 6.1 s (8 waiting × 0.2 s + 1,536 ÷ 4,000 + 512 × 8 ms; prompt + `max_tokens` can't exceed 2,048), well under 30 s, so `deadline_unmeetable` never fires. And with 100,000 KV tokens, a worker under 90% full has about 10,000 free, more than any request needs (2,048 at most), so `no_headroom` never fires either; it can only fire on a worker that holds fewer than about 20,480 tokens. The tests reach both by setting their inputs directly. They start to matter once the speeds are measured, the timeout comes from the request, or a worker's KV cache is small (for example, two workers sharing one GPU).
- **`KV_CAPACITY_TOKENS` is a placeholder** (100,000). The real number comes from vLLM's startup log ("GPU KV cache size: ... tokens").
- **Numbers are up to a second old.** Requests sent since the last reading aren't counted, so a burst between readings can all pass the KV, queue and headroom rules on one worker.
- **The tenant is trusted as sent.** Nothing checks who is asking.
- **Budgets live in memory.** They reset when the gateway restarts, and two gateways wouldn't share them.
- **The 512 default shortens the usable prompt.** Every request has `max_tokens` of at most 512, so a prompt over 1,536 tokens (about 6,000 characters) gets `too_long_for_model` unless the client asks for fewer output tokens. That usually fires before the guard's 8,000-character limit.
- **No queue yet.** A busy worker means an immediate 503; the priority queue will hold requests briefly instead.

## Tests

`tests/test_admission.py`: one test per rule, budget refill, other tenants unaffected, a shed request not charged, no worker numbers giving `no_signal`, and the tenant rule coming before the worker rules. `tests/test_gateway.py`, `test_over_budget_is_429_with_retry_after_and_never_reaches_worker`: the same through the gateway. `tests/test_tokens.py`: chat-template counting and the fallback.
