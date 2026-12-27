# 05 Priority queue

`control/scheduler.py`, `Scheduler`. Every admitted request waits here, even if only for a moment, and leaves when a worker can take it, most urgent first.

Adapted in part from the instructor's Class 6 `gateway/admission.py` (`_queue_gate()`) and `gateway/signals.py` (`effective_deadline()`, `queue_bound()`); see "Changes from hers" below.

## How it works

1. **Class.** The tenant (`X-Tenant` header) decides the class. Tenants listed in `INTERACTIVE_TENANTS` (default `chat`) are interactive; everyone else, including requests without the header, is batch.
2. **Deadline.** Arrival time + the class's budget: **10 s** for interactive, **30 s** for batch. The budget is time to a finished answer.
3. **Order.** Earliest deadline first (EDF). Equal deadlines go in arrival order.
4. **Slots.** Each worker takes at most `MAX_IN_FLIGHT` (16) requests from us at a time; a worker that has just come back gets 4, then 8, while the ramp runs ([08 Ramp](08-ramp.md)). When one is answered, its slot frees and the line is checked again.
5. **Sending.** For each waiting request, most urgent first, the queue asks routing for a worker with a free slot (`routing.pick()`) and checks it with admission's worker rules (`check_worker()`: KV pressure, vLLM's own queue, free KV, time to finish). If it passes, the request goes there.
6. **When the line is checked.** When a request arrives, when one finishes, and every 50 ms (`Scheduler.run()`), so deadlines and new `/metrics` readings take effect even when nothing else happens.

Every answer for a request that joined the line carries `X-Queue-Ms`, how long it waited: the worker's answer, a drop from the line, or the fallback's answer ([06 Overflow](06-overflow.md)).

**Why the gateway holds the line, not vLLM.** vLLM serves its own waiting requests first come, first served. Anything we forward loses its place in our order. Capping each worker at 16 keeps the waiting here, where the order is ours.

**Why EDF.** One rule gives both priority and aging. Interactive requests have tighter deadlines, so they go first. A batch request's deadline gets closer the longer it waits, so after about 20 s it is ahead of any new interactive request and doesn't starve.

## Three guards on plain EDF

| Problem | What would go wrong | What we do |
|---|---|---|
| **Overload domino** | Under overload EDF always serves the request closest to its deadline, often too late to finish. The worker spends its time on a request that fails anyway, and the next one goes the same way, until almost everything misses. | Before sending, compare the request's time left with admission's time estimate on the best worker. If no worker can finish it in time, drop it (`503 queue_timeout`) and look at the next one. Workers only get requests that can still succeed. |
| **Head-of-line blocking** | A large request that fits on no worker right now (not enough free KV, for example) would block every smaller request behind it. | Skip it, and send requests behind it that do fit. Each time one passes it, its skip count goes up. At `MAX_SKIPS` (3) nothing more may pass, so it goes next, or times out. |
| **Full line** | The line could grow without limit. | At `MAX_QUEUE` (64) waiting, a new batch request gets `503 queue_full`. A new interactive request instead pushes out the newest batch request, which gets `503 queue_full`. |

A request that leaves the line without reaching a worker (dropped, pushed out, client disconnected) gets its tokens back from its tenant budget.

## Ways out of the line

| Outcome | Status | Retry-After | When |
|---|---|---|---|
| Sent to a worker | worker's answer | | a worker with a free slot passes the worker rules |
| `queue_timeout` | 503 | 2 s | it waited until no worker could finish it before its deadline |
| `deadline_unmeetable` | 429 | none | the estimate is over its class's whole budget, so it never could have made it |
| `queue_full` | 503 | 2 s | the line was full (refused on arrival, or pushed out by an interactive request) |
| `no_signal` | 503 | 1 s | no worker had fresh numbers until its deadline passed |
| `warming_up` | 503 | 5 s | workers had numbers, but none was warm until its deadline passed |
| client gone | (499, not seen) | | the client disconnected; checked every 0.5 s |
| `queue_wait` | 503 | 2 s | overflow on, interactive, waited 2 s and the fallback took it (the client sees this only if the fallback call then fails) |

`queue_timeout` and `queue_full` are 503s on purpose: "we were too busy" is what overflow to the fallback model handles ([06 Overflow](06-overflow.md)). With overflow on, an interactive request also leaves the line after 2 s (`503 queue_wait`).

## Decisions

| Decision | Chosen | Not chosen | Why |
|---|---|---|---|
| Where requests wait | In the gateway, with a slot cap per worker | Forward everything and let vLLM queue | vLLM's queue is first come, first served, so our order would be lost. |
| | | vLLM's priority scheduling (`--scheduling-policy priority`, a `priority` value per request) | Simpler, but it can't drop requests that can no longer finish or refuse when full, and needs checking on our vLLM 0.13. Worth comparing in the load test. |
| Order | Earliest deadline first | Strict priority (all interactive before any batch) | Strict priority starves batch under steady interactive load. |
| | | Random or lottery order | Adds no fairness EDF lacks, and makes tests and the demo harder to explain. Randomness is in routing instead, for near ties. |
| Aging | Built into EDF | Her `effective_deadline()` (deadline − wait × gain) | With EDF a waiting request already moves up; a second aging term adds a knob without changing the outcome much. |
| Class | From the tenant, set by the gateway | A `priority` field from the client (hers reads one, never uses it) | A client could just claim to be interactive. |
| Interactive budget | 10 s | 5 s | With the placeholder speed (8 ms per output token) a default 512-token answer alone takes about 4 s, so 5 s would leave under a second to wait. Revisit with measured speeds. |
| Slot cap | 16 per worker | Her `--max-num-seqs` 8, or vLLM's 256 | Small enough that vLLM rarely queues, large enough to batch. To tune in the load test: lower gives better ordering, higher gives more throughput. |
| Line cap | Fixed 64 | Her max(32, arrivals per second × 1 s) | Deadlines and the time-left drop already keep the line short; the cap only stops it growing without limit. |
| Drop that still has time but can't finish | `503 queue_timeout` | `429 deadline_unmeetable` | It failed because we were busy, not because the request asked too much, so it is a 503 and can overflow. |
| Refunds | Tokens back if it never reached a worker | Charge on arrival, no refund | The tenant shouldn't pay for our being busy. |

## Changes from hers

- Hers records each request and caps the count, then places it right away, so nothing waits. Ours is a real line.
- Hers reads a `priority` field but never uses it, and `effective_deadline()` is never called. Ours orders by deadline.
- Class comes from the tenant, not the client.
- Fixed line cap instead of her arrival-rate bound.

## Known gaps

- **The time-left check trusts the time estimate**, which still uses her placeholder speeds. Too slow an estimate drops requests that would have made it; too fast lets hopeless ones through.
- **The estimate counts vLLM's waiting requests but not our line.** That's fine for the drop (it only asks "if sent now"), but a request near the back of a long line isn't told early that it won't make it; it waits until its time runs out.
- **`queue_depth` almost can't fire now.** With at most 16 requests per worker from us and vLLM batching up to 256, vLLM rarely has anything waiting. The rule stays for traffic that reaches vLLM some other way.
- **`deadline_unmeetable` still can't fire with defaults.** The slowest possible estimate (about 6.1 s) is under the 10 s interactive budget. `queue_timeout` is the drop that fires under load.
- **A held request can block the line until it times out.** After 3 skips nothing passes it; if no worker frees enough KV for it, everything behind it waits up to its deadline (at most 30 s). Bounded, but visible under a burst of large requests.
- **One tenant can fill the interactive class.** EDF doesn't look at who sent a request. The tenant budget limits each tenant's tokens a minute; fair turns between tenants (deficit round robin) would go further.
- **Skip and hold almost never happen with today's defaults.** A large request is skipped only if one worker rule fails for it but not for a smaller one behind it. With 100,000 KV tokens `no_headroom` can't fire ([03 Admission](03-admission.md#known-gaps)), which leaves only the time-left rule. It starts to matter with a real (smaller) KV size, for example two workers sharing one GPU.
- **Client disconnects are noticed within 0.5 s** while waiting; after sending, the request runs to the end on the worker.
- **Waiters rely on the 50 ms re-check.** If it ever stopped, a waiting request would still give up 1 s past its deadline (`503 queue_timeout`), and the error is logged; the re-check itself catches and logs errors so it keeps running.

## Tests

`tests/test_scheduler.py`: sending at once, waiting for a slot, interactive ahead of earlier batch, waited batch ahead of new interactive, arrival order on ties, the time-left drop (and the request behind it still going), `deadline_unmeetable`, a drop caused by load being 503 not 429, waiting then `no_signal`, skip-then-hold for a large request (one request per pass, and many ready in one pass), drops while held, line full for batch and for interactive, refunds, client disconnect, cancellation while waiting and after a worker was given (slot and tokens back), a failing disconnect check still cleaning up, slots per worker, the 50 ms re-check dropping a request with no traffic, the re-check surviving an error, and the waiter's own backstop. `tests/test_gateway.py`: a chat request jumping the line end to end, `503 queue_full`, the `X-Queue-Ms` header, a client hanging up while in line (out of line, tokens back, no slot used), and the `INTERACTIVE_TENANTS` list parsing.

Two of these were checked against the bugs they guard: putting back the old skip-cap line, or the old 429 rule, makes the one-pass and load-drop tests fail.

A live run on the Mac (two fake workers taking 1 s each, `MAX_IN_FLIGHT=1`, six batch requests then two chat requests 0.3 s later): the two chat requests went out next (about 0.6 s in line), ahead of the four batch requests still waiting (about 1.9 and 2.9 s in line).
