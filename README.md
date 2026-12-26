# Inference final project

Request path today: `curl → our gateway (guard → pick a worker → admission) → one of two workers`. On your Mac the workers are fakes that return a canned answer. The priority queue, overflow, warmup and monitoring come next, one reviewed step at a time.

## Files

| File | What it is | Source |
|---|---|---|
| `control/gateway.py` | Our gateway: guard each request, count its tokens, pick a worker, admit it, forward it | Ours; forwarding pattern from Class 5 `gateway.py` |
| `control/guard.py` | Rejects bad requests before they reach the GPU | Adapted from Class 6 `app/guardrails.py` |
| `control/tokens.py` | Counts prompt tokens with TinyLlama's chat template and tokenizer | Ours |
| `control/admission.py` | Sheds requests we can't handle right now: tenant budget, KV memory, queue, deadline | Adapted from Class 6 `gateway/signals.py` and `gateway/admission.py` |
| `control/routing.py` | Reads each worker's `/metrics` once a second and picks the least-loaded worker | Load score from Class 6 `gateway/signals.py`, metrics parsing from `router/pools.py` |
| `cluster/mock_worker.py` | Fake vLLM worker for local tests, with a vLLM-style `/metrics` | Ours |
| `cluster/baseline.sh`, `cluster/_common.sh` | Start the real vLLM worker on EC2 | Class 5, bound to `127.0.0.1` |
| `tests/` | Guard, admission, routing, token and gateway tests. No servers needed; the token test downloads the tokenizer once (skipped offline) | Ours |
| `reference/class5/` | The instructor's Class 5 gateway, unchanged, kept to compare against. Nothing runs from here | Class 5 |
| `experiments.md` | Optional experiments, parked until the required project works | |

## Read the code in request order

1. `control/gateway.py`, `chat_completions()`: receives `/v1/chat/completions`, rejects a body that isn't a JSON object (`bad_json`), runs the guard, counts prompt tokens, picks a worker, runs admission on it, then calls `forward()`.
2. `control/guard.py`, `inspect()`: each check returns a reason code (`model_not_allowed`, `no_messages`, `stream_not_supported`, `bad_max_tokens`, `prompt_too_long`, `empty_prompt`). A missing `max_tokens` defaults to 512, and one that is too high is capped at 512, not rejected. Streaming is rejected for now because the gateway doesn't stream yet.
3. `control/admission.py`, `admit()`: checks its rules in order and the first one that fails decides. Reasons: `too_long_for_model` (400, prompt + `max_tokens` over TinyLlama's 2,048-token window), `tenant_tokens` (429, the tenant spent its 10,000 tokens per minute), `no_signal` (503, worker numbers older than 5 s), `kv_pressure` (503, KV cache over 90% full), `queue_depth` (503, more than 8 waiting in vLLM), `no_headroom` (503, not enough free KV for prompt + `max_tokens`), `deadline_unmeetable` (429, estimated time is over the 30 s timeout). A tenant is charged only when admitted. The tenant comes from the `X-Tenant` header (default `default`) and is trusted as sent; nothing checks who is asking yet. The worker numbers are the picked worker's latest `/metrics` reading. `no_signal` also covers having no reading from any worker.
4. `control/routing.py`, `pick()`: runs before admission. Among workers with a reading under 5 s old, it ranks by load, the instructor's `score_load`: (waiting + running) / 256 + KV usage. 256 is vLLM's default batch limit on our GPU. It returns the least-loaded worker that passes admission's worker rules (`check_worker()`); if none passes, the least-loaded one, so admission reports why. Between readings the gateway counts its own requests still waiting for an answer (`in_flight`) and uses that when it is higher than vLLM's count, so a burst between readings spreads across both workers when their loads are close. That count adds only 1/256 per request, while KV usage stays at its last reading, so a worker reading a few percent less KV still takes the first several requests of a burst; admission's headroom and queue rules also use the last reading. A worker that refuses a connection, or doesn't accept one in time, gets no traffic until its next good reading. A metric value that isn't a number (NaN) counts as a failed reading. Why least-loaded and not her power of two choices: with two workers, sampling two means checking both, which is least-loaded.
5. `control/routing.py`, `poll()` and `scrape()`: the background task, started in `lifespan()`, that reads `vllm:num_requests_waiting`, `vllm:num_requests_running` and `vllm:kv_cache_usage_perc` from each worker every second.
6. `control/tokens.py`, `load_counter()`: the token count admission uses, loaded once at startup. If the tokenizer can't load, it falls back to about 4 characters per token and logs a warning.
7. `control/gateway.py`, `forward()`: posts to the picked worker and returns its answer and status unchanged, with an `X-Worker` header naming the worker. If the worker is down, slow or drops the connection, the gateway answers `502 worker_unreachable`, `504 worker_timeout` or `502 worker_error`.
8. `control/gateway.py`, `lifespan()`: at startup, creates the shared HTTP client, the token counter, the tenant budgets and the workers, and starts the `/metrics` poller.
9. `tests/test_guard.py`, `tests/test_admission.py`, `tests/test_routing.py`, then `tests/test_gateway.py`: what each rule should do. `test_rejected_request_never_reaches_worker` proves a rejected request never reaches the worker.

## Run it on your Mac

From `final-project/`. Run the tests:

```bash
.venv/bin/python -m pytest -q
```

Or run it live. Terminal 1, two fake workers. `MOCK_DELAY_S=1` makes each answer take a second, so requests overlap:

```bash
MOCK_DELAY_S=1 .venv/bin/python -m uvicorn cluster.mock_worker:app --host 127.0.0.1 --port 8000 &
MOCK_DELAY_S=1 .venv/bin/python -m uvicorn cluster.mock_worker:app --host 127.0.0.1 --port 8001
```

Terminal 2, the gateway:

```bash
.venv/bin/python -m uvicorn control.gateway:app --host 127.0.0.1 --port 8766
```

Terminal 3, send a request to **8766 (gateway)**, not 8000 or 8001 (workers). Add `-i` to see which worker answered (`x-worker`):

```bash
curl -s http://127.0.0.1:8766/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"texttinyllama","messages":[{"role":"user","content":"What is prefill?"}]}'
```

Send several at once (end the curl with `&` and repeat it) to see them split across `worker-0` and `worker-1`. Stop one worker and, after its next missed reading (about a second), all traffic goes to the other; a request sent in that gap gets `502 worker_unreachable` and also takes the worker out. Stop both to see `503 no_signal`. Change the model to `gpt-5` to see a `400 model_not_allowed`. Add `-H 'X-Tenant: batch'` and repeat the request about 20 times to see `429 tenant_tokens`; another tenant still gets through.

Settings (environment variables): `WORKER_URLS` (comma-separated, default `http://127.0.0.1:8000,http://127.0.0.1:8001`), `SERVED_MODEL` (default `texttinyllama`), `TOKENIZER` (default `TinyLlama/TinyLlama-1.1B-Chat-v1.0`) and `KV_CAPACITY_TOKENS` (per worker, default `100000`, a placeholder until we read vLLM's startup log). The gateway downloads the tokenizer (a few MB) from Hugging Face on first start.

If the venv is missing: `uv venv --python 3.12 && uv pip install -r requirements.txt`.

## Later: the real worker on EC2

Copy `cluster/baseline.sh` and `cluster/_common.sh` to EC2, activate `~/vllm-env`, stop any existing vLLM on port 8000 (`tmux kill-session -t vllm`), and run `bash baseline.sh`. It serves TinyLlama as `texttinyllama` on `127.0.0.1:8000`. Then tunnel from the Mac:

```bash
ssh -F ../week-5-hw/ssh_config -N -o ExitOnForwardFailure=yes -L 8000:127.0.0.1:8000 class5
```

That is one worker; the second (port 8001, with the GPU memory split between the two) is the next EC2 step. Until then, set `WORKER_URLS=http://127.0.0.1:8000`. The gateway and curl stay the same. Not yet run with the new gateway.

## Credit

Adapted from the instructor's [jigglypuff-code](https://github.com/goabiaryan/jigglypuff-code): Class 5 at [`2576ad3`](https://github.com/goabiaryan/jigglypuff-code/tree/2576ad3b22917d5e645ed35c0cc3e1ae61ea0eef/class5) (gateway forwarding, worker scripts) and Class 6 at [`1b1284a`](https://github.com/goabiaryan/jigglypuff-code/tree/1b1284a3f26f6cae7a6c65bc7f31cab45f6f7f58/class6) (guard, admission rules and shed codes, load score, `/metrics` parsing).
