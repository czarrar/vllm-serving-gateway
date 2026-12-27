# 06 Overflow

`control/overflow.py`, `Overflow`, called from `control/gateway.py` (`overflow_or()`), and from `Scheduler.wait()` for the early leave. When we would refuse a request because we are busy, or because the worker we picked can't be reached, the request goes to a second, fallback model instead. The instructor's example is Superlinked serving Qwen3.5 4B through an OpenAI-compatible API.

Adapted from the instructor's Class 6 `router/overflow.py` (`Overflow.send()`, `_clamp_max_tokens()`, `_backup_http()`) and `class6/.env.example`; see "Changes from hers" below.

## How it works

1. **Off by default.** Overflow is on only when `OVERFLOW_BASE_URL` is set; `OVERFLOW_MODEL` is then required.
2. **Which refusals leave.** Only refusals that mean "we are busy" (see the table below). The gateway calls overflow at each place it refuses one: admission, joining the line, leaving the line, and a failed connection to the worker.
3. **Interactive requests leave early.** An interactive request that has waited `OVERFLOW_PATIENCE_S` (2 s) in line goes to the fallback (`queue_wait`), if overflow can take it then. The check is in `Scheduler.wait()` and takes the call under the caps (`Overflow.reserve()`) in the same step as leaving the line, with no pause between, so a worker can't be given to it in between and a burst can't leave more requests than the caps allow. If overflow can't take it, it stays in line and asks again every 0.5 s. A client that has disconnected is noticed before the check, so it never uses a call. Batch requests wait for the line's normal drop.
4. **The call.** The guarded request is sent with `model` set to `OVERFLOW_MODEL`, `max_tokens` capped at `OVERFLOW_MAX_TOKENS` (64) and `n` set to 1. `max_completion_tokens` and `best_of` are dropped, since they would get past the token cap. The guard has already refused `n` above 1 and removed `max_completion_tokens`; overflow does this again so its cap doesn't depend on the guard. Other fields (`temperature`, for example) pass through. The key goes in `Authorization: Bearer`. One call gets `OVERFLOW_TIMEOUT_S` (20 s).
5. **Limits.** Checked before every call (table below). A request that can't go gets the local refusal it would have had.
6. **Failure.** If the fallback answers anything but a 200 with a JSON object, or can't be reached, the client gets the local refusal, marked `X-Overflow: error`.
7. **Tokens.** Overflow doesn't charge the tenant budget. A request that joined the line and then left for the fallback was refunded, like any request that never reached a worker; so is one whose worker refused the connection.

Every answer from `/v1/chat/completions` carries `X-Via`: `local` or `overflow`. A fallback answer also carries `X-Overflow-Reason` (the refusal it replaced), and no `X-Worker`. Any answer for a request that joined the line, from the fallback or a refusal, also carries `X-Queue-Ms`. A local refusal that could have left carries `X-Overflow` with why it didn't: `off`, `total_cap`, `minute_cap`, `paused` or `error`.

`GET /stats` returns the counts: calls made, by reason, how many succeeded and failed, skipped requests by why, calls left under the total cap, and seconds left on a pause.

## Which refusals leave

| Reason | Status | Leaves? | Why |
|---|---|---|---|
| `no_signal` | 503 | yes | No worker has fresh numbers; the fallback is the only place that can answer |
| `warming_up` | 503 | yes | No worker is warm yet ([07 Warmup](07-warmup.md)); same reason |
| `queue_full` | 503 | yes | We are full |
| `queue_timeout` | 503 | yes | No worker could finish it in time |
| `queue_wait` | 503 | yes | Interactive, waited 2 s in line; made only after taking a call under the caps. The client sees it only if that call then fails |
| `worker_unreachable` | 502 | yes | The connection was refused, so nothing ran; it can't be answered twice |
| `worker_timeout` | 504 | no | Covers a worker still generating; sending it again could answer twice |
| `worker_error` | 502 | no | The worker dropped the connection mid-answer; same |
| `tenant_tokens`, `deadline_unmeetable` | 429 | no | The tenant asked for too much; overflow would let it skip its budget |
| any 400 | 400 | no | The request is wrong; the fallback would refuse it too |
| the worker's own error status | passed through | no | The worker answered; we don't second-guess it |
| `kv_pressure`, `queue_depth`, `no_headroom` | 503 | (never sent) | Worker rules: a failing worker makes the request wait in line, so clients never see these |

## Spend limits

| Limit | Setting | Default | Skip note |
|---|---|---|---|
| Overflow on | `OVERFLOW_BASE_URL` | empty (off) | `off` |
| Total calls since start | `OVERFLOW_MAX_REQS` | 20 (her `.env.example`; her code has no cap when unset) | `total_cap` |
| Calls in the last 60 s | `OVERFLOW_PER_MIN` | 10 | `minute_cap` |
| Pause after failures in a row | `OVERFLOW_ERRORS_TO_PAUSE`, `OVERFLOW_PAUSE_S` | 3, 30 s | `paused` |
| Output tokens per call | `OVERFLOW_MAX_TOKENS` | 64 (hers) | (capped, not skipped) |
| Time for one call | `OVERFLOW_TIMEOUT_S` | 20 s | (counts as a failure) |
| Interactive patience | `OVERFLOW_PATIENCE_S` | 2 s | |

A call is counted when it is made, before the answer, so requests arriving together can't all pass the same cap. Failed calls count against both caps. Negative caps, a zero timeout, or `OVERFLOW_BASE_URL` without `OVERFLOW_MODEL` stop the gateway at startup, before the tokenizer loads.

## Decisions

| Decision | Chosen | Not chosen | Why |
|---|---|---|---|
| Where overflow is decided | At each refusal, by reason code | Hers: wrap the whole local path and look at the status | A status alone can't tell a 502 that never connected (safe to resend) from one that may have run. |
| What leaves | 503s and `worker_unreachable` | Every failure | Resending a request a worker may have answered could answer it twice, and 429s would let a tenant skip its budget. |
| Interactive patience | Leave after 2 s in line | Leave only on the line's drop, like batch | Interactive has a 10 s budget; waiting for the drop means most of it is gone before the fallback starts. 2 s keeps the normal case local: in the queue's live run, chat waited about 0.6 s. |
| | | Leave when an estimate says it will miss | The time estimate doesn't count our own line ([05](05-priority-queue.md#known-gaps)), so it can't say early that a request near the back will miss. |
| Batch | Overflows on the drop only | Never overflow batch | A dropped batch request can still be answered, within the same caps. |
| When the fallback fails | The local refusal (503 with `Retry-After`) | The fallback's error (hers) | The client gets a status it already knows how to retry. |
| Repeated failures | Pause after 3 in a row, 30 s | Keep trying | A down fallback would add up to 20 s to every refusal. |
| Tenant budget | Not charged for overflow (refunded) | Charge as if local | The budget protects our workers; the caps protect spend. |
| Where the early leave is decided | Inside `Scheduler.wait()`, in one step with taking the call | A timer in the gateway that cancels the wait | The first version did that. The review found that a cancel arriving just after a worker was given leaked the worker's slot, and that a burst could leave the line and then find the cap used up. |
| Fallback client | Its own HTTP client | Share the workers' client | The workers' client has a 600 s timeout and long generations hold its connections. |

## Changes from hers

- Hers wraps the local path and overflows on any 503 or 529; ours is called per refusal reason, adds `502 worker_unreachable`, and never resends a request a worker may have run.
- Hers retries a local 500 once; ours doesn't retry locally. Hers keeps `slice_oom` local even on a 503; we have no such reason.
- Hers sends only `model`, `messages` and `max_tokens`, with the request's own timeout; ours passes the other guarded fields through (`temperature`, `logprobs`...), forces `n` to 1, drops `max_completion_tokens` and `best_of`, and uses `OVERFLOW_TIMEOUT_S`.
- Her `OVERFLOW_MAX_REQS` has no default in code (20 comes from `.env.example`), and a negative value means no cap; ours defaults to 20 and refuses negatives.
- New: per-minute cap, pause after repeated failures, early leave for interactive requests, `X-Overflow` and `/stats`.
- Hers returns the backend's error when it fails; ours returns the local refusal.
- Hers uses the OpenAI client or `urllib`, which blocks; ours uses async `httpx`.
- Same: env names, 64-token cap, `X-Via`, and a module that knows nothing about admission, routing or the queue.

## Run it

On the Mac, with fake workers and a fake fallback (`cluster/mock_overflow.py`, no spend):

```bash
.venv/bin/python -m uvicorn cluster.mock_overflow:app --host 127.0.0.1 --port 8100
OVERFLOW_BASE_URL=http://127.0.0.1:8100/v1 OVERFLOW_MODEL=mock-fallback \
  .venv/bin/python -m uvicorn control.gateway:app --host 127.0.0.1 --port 8766
```

`MOCK_OVERFLOW_FAIL=1` makes the fake fallback answer 503, to see the pause.

`.env.example` has these settings. Copy it to `.env` (gitignored) and run `set -a; source .env; set +a` before starting the gateway.

### Which fallback

| Fallback | Settings | Status |
|---|---|---|
| **Fake** (`cluster/mock_overflow.py`) | `OVERFLOW_BASE_URL=http://127.0.0.1:8100/v1`, `OVERFLOW_MODEL=mock-fallback` | **In use.** All tests and the Mac demo |
| **Amazon Bedrock**, gpt-oss-20b | `OVERFLOW_BASE_URL=https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1`, `OVERFLOW_MODEL=openai.gpt-oss-20b-1:0`, `OVERFLOW_API_KEY=<Bedrock API key>` | Planned for one real run when the EC2 workers are up. Not run yet |
| Superlinked, Qwen3.5 4B (her example) | `OVERFLOW_BASE_URL=https://api.superlinked.com/v1`, `OVERFLOW_MODEL=Qwen/Qwen3.5-4B` | Not planned; credits unknown |

**Why Bedrock works without code changes.** Bedrock serves the OpenAI Chat Completions API at `/openai/v1/chat/completions` on its `bedrock-runtime` endpoint and accepts a Bedrock API key as `Authorization: Bearer`, which is the call overflow already makes ([AWS docs](https://docs.aws.amazon.com/bedrock/latest/userguide/inference-chat-completions.html)). gpt-oss-20b is a small open model (Apache 2.0), offered in-region in us-west-2, where our EC2 box runs ([model card](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-oss-20b.html)).

**To check in the first Bedrock run:**
- **Reasoning may use up the 64 tokens.** gpt-oss reasons by default (the model card says so). If its reasoning counts toward `max_tokens`, as it does for OpenAI's reasoning models, a 64-token answer can come back empty. Try sending `reasoning_effort: "low"`, or raise `OVERFLOW_MAX_TOKENS`.
- **API key or AWS credentials.** If the account doesn't allow Bedrock API keys, the endpoint also takes AWS credentials (SigV4 signing), which needs a small change to sign each request with botocore.
- **Fields it accepts.** We send `n: 1` and pass other fields through; Bedrock may reject some that vLLM accepts.


## Known gaps

- **Caps are for the whole gateway, not per tenant.** One tenant's burst can use all 20 calls.
- **Answers are cut at 64 tokens** and come from a different model (Qwen3.5 4B, not TinyLlama). `X-Via` and the body's `model` tell the client; the answer's `finish_reason` will often be `length`.
- **A `queue_wait` request that the fallback fails is not put back in line.** It gets `503 queue_wait`.
- **Patience is a fixed 2 s**, not based on how long the request would wait.
- **A connect timeout stays local, and isn't refunded.** It never connected, so it would be safe to resend, but it shares `worker_timeout` with read timeouts. Splitting the reason would fix it.
- **Counts reset when the gateway restarts**, including the total cap.
- **Not run against a real fallback yet.** Only the fake one. Bedrock is the planned real one (see "Which fallback"); its latency and limits are unmeasured.

## Tests

`tests/test_overflow.py`:
- **What leaves:** `no_signal` going to the fallback (its model, `max_tokens` capped at 64, `n` forced to 1, `max_completion_tokens` dropped, other fields kept, URL, key); `send()` keeping its own cap when handed `n`, `max_completion_tokens` and `best_of` directly; `queue_full` leaving; 429s never leaving; only a refused connection leaving (not read timeouts or dropped connections); every gateway 503 being either a leaving reason or a worker rule.
- **Headers:** `X-Via: local` on local answers and 400s; `X-Queue-Ms` on fallback answers and on a `queue_wait` refusal.
- **Limits:** off, the total cap, the per-minute cap resetting after 60 s, the pause after failures and recovery; three kinds of fallback failure each returning the local refusal; bad settings refused, and failing startup before the tokenizer loads.
- **Early leave:** an interactive request leaving after its patience (out of line, refunded, no slot used); batch not leaving early; an interactive request staying in line when the total cap is used up or overflow is paused; a burst of four with two calls left (two leave, two are served locally, none get `queue_wait`); the fallback failing after the leave (`503 queue_wait`, `Retry-After: 2`, `X-Overflow: error`); a client cancelled in line with overflow on (out of line, refunded).
- **Other:** a refused connection being refunded, `/stats`, the fake fallback, shutdown closing the fallback client, and `overflow.py` importing none of the gateway's other modules.

`tests/test_scheduler.py`: the early leave after patience (asked again after a no, refunded), patience 0 asking at once, a gone client never asked, and no early leave once a worker is given.

A live run on the Mac (two fake workers taking 1 s each, `MAX_IN_FLIGHT=1`, `OVERFLOW_PATIENCE_S=0.5`, the fake fallback; six batch requests, then two chat requests 0.2 s later): both chat requests went to the fallback (`queue_wait`, `X-Queue-Ms` 501 and 502), and the six batch requests stayed local (0 to 1.9 s in line). With both workers stopped and their numbers stale, the next request went to the fallback (`no_signal`). `/stats` showed 3 calls, 3 succeeded, 17 left.
