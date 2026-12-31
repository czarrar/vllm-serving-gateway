# Inference final project

Request path today: `curl → our gateway (guard → admission → priority line → pick a worker) → one of two workers`. On your Mac the workers are fakes that return a canned answer. When the gateway is too busy it can send a request to a fallback model instead (overflow; a fake one on the Mac). A worker gets traffic only after warmup says it is warm, and then only a few requests at a time until the ramp has seen its time to first token hold. Prometheus reads the gateway's and the workers' `/metrics`, and Grafana shows four dashboards.

## Files

| File | What it is | Source |
|---|---|---|
| `control/gateway.py` | Our gateway: guard each request, count its tokens, admit it, queue it, forward it | Ours; forwarding pattern from Class 5 `gateway.py` |
| `control/guard.py` | Rejects bad requests before they reach the GPU | Adapted from Class 6 `app/guardrails.py` |
| `control/tokens.py` | Counts prompt tokens with TinyLlama's chat template and tokenizer | Ours |
| `control/admission.py` | Refuses requests that are too long or over the tenant budget; checks each worker's load before the line sends there | Adapted from Class 6 `gateway/signals.py` and `gateway/admission.py` |
| `control/routing.py` | Reads each worker's `/metrics` about once a second and picks the least-loaded worker (random on near ties) | Load score from Class 6 `gateway/signals.py`, metrics parsing from `router/pools.py` |
| `control/scheduler.py` | The priority line: earliest deadline first, interactive tenants ahead of batch, at most 16 requests per worker | Ours; deadline drop idea from Class 6 `gateway/admission.py` |
| `control/overflow.py` | Sends requests refused for load to a fallback model, with spend caps | Adapted from Class 6 `router/overflow.py` |
| `control/warmup.py` | Sends practice requests to each cold worker and declares it warm once its time to first token settles | Ours; idea from Class 6 `router/warmup.py` |
| `control/ramp.py` | Gives a worker that has just come back 4 slots in the line, then 8, then 16, while its time to first token (from vLLM's `/metrics`) holds | Ours |
| `control/metrics.py` | The gateway's `/metrics`: every answer counted by stage, reason and worker, time to answer and time in line by priority, and each worker's slots, readiness, warmup and ramp state | Ours; metric set after Class 7 `gateway/metrics.py` |
| `monitoring/` | Prometheus and Grafana in `docker compose`; `dashboards.py`, which writes the four dashboards; `alerts.yml`, four alerts that page and one ticket, with promtool tests in `alerts_test.yml` | Layout from Class 5 `monitoring/`; panel helpers from Class 7 `observability/dashboards.py`; alert file layout from Class 8 `prometheus-alerts.yaml` |
| `cluster/mock_worker.py` | Fake vLLM worker for local tests, with a vLLM-style `/metrics`, streaming, and an optional slow start | Ours |
| `cluster/mock_overflow.py` | Fake fallback model for local tests; can be set to fail | Ours |
| `cluster/baseline.sh`, `cluster/_common.sh` | Start the real vLLM worker on EC2 | Class 5, bound to `127.0.0.1` |
| `tests/` | Guard, admission, routing, queue, overflow, warmup, ramp, metrics, dashboard, alert, token and gateway tests. No servers needed; the token test downloads the tokenizer once (skipped offline) | Ours |
| `reference/class5/` | The instructor's Class 5 gateway, unchanged, kept to compare against. Nothing runs from here | Class 5 |
| `DESIGN.md`, `docs/` | The design summary and a page per component | Ours |
| `.env.example` | Overflow settings: the fake fallback now, Bedrock later | Layout from Class 6 `.env.example` |
| `experiments.md` | Optional experiments, parked until the required project works | |
| `experiments/` | Studies of vLLM itself on Modal, separate from the final project; first one is [`kv-cache/`](experiments/kv-cache/README.md) | Ours |

## How it works

[`DESIGN.md`](DESIGN.md) is the one-page summary of the design and its decisions. [`docs/`](docs/README.md) has a page per component: the [request path](docs/01-request-path.md), [guard](docs/02-guard.md), [admission](docs/03-admission.md), [routing](docs/04-routing.md), [priority queue](docs/05-priority-queue.md), [overflow](docs/06-overflow.md), [warmup](docs/07-warmup.md), [ramp](docs/08-ramp.md), [metrics and dashboards](docs/09-metrics.md) and [alerts](docs/10-alerts.md), each with its rules, decisions, known gaps and tests.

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

To see the priority line, start the gateway with `MAX_IN_FLIGHT=1` (one request per worker at a time), send six requests at once, then two more with `-H 'X-Tenant: chat'`. Add `-i` to see `x-queue-ms`: the chat requests go out next, ahead of the batch requests that arrived first.

To see warmup, start the workers with `MOCK_COLD_REQUESTS=7` (their first 7 requests, one practice round, are each 0.5 s slower). For the first couple of seconds the gateway answers `503 warming_up`; then `curl -s http://127.0.0.1:8766/stats` shows each worker `warm`, with the slowest time to first token per round (about 500 ms, then a few ms). Stop a worker for more than 10 s and `/stats` shows it `cold`; start it again and it is warmed again before it gets traffic. With the default fake workers warmup takes well under a second. `WARMUP=0` turns it off.

To see the ramp, start the workers with `MOCK_DELAY_S=0.2` and the gateway with `RAMP_STEP_S=2`, then keep about 40 requests going at once (with several `x-tenant` values, so no tenant runs out of budget). The `ramp` section of `/stats` shows each worker at 4 slots, then 8, then `full`, with the p95 and mean time to first token of each step. Restart a worker with `MOCK_LOAD_S=0.1` (each request waits 0.1 s more for every request already running) and its time to first token at 8 slots is worse than at 4, so it goes back to 4; after 8 tries it stays at 4, shown as `capped`. `RAMP=0` turns it off.

To see the dashboards, start Docker, then `cd monitoring && docker compose up -d` while the workers and gateway run. Grafana is at http://127.0.0.1:3000 (admin / admin), in the Gateway folder; `curl -s http://127.0.0.1:8766/metrics` shows the gateway's own numbers ([09 Metrics](docs/09-metrics.md#run-it)). Alerts are at http://127.0.0.1:9090/alerts and on the Gateway dashboard ([10 Alerts](docs/10-alerts.md)).

To see overflow, start the fake fallback in another terminal (`.venv/bin/python -m uvicorn cluster.mock_overflow:app --host 127.0.0.1 --port 8100`) and the gateway with `OVERFLOW_BASE_URL=http://127.0.0.1:8100/v1 OVERFLOW_MODEL=mock-fallback`. Stop both workers and wait a couple of seconds: requests come back from the fallback with `x-via: overflow`. Or repeat the priority-line run with `OVERFLOW_PATIENCE_S=0.5`: the chat requests go to the fallback after half a second in line. `curl -s http://127.0.0.1:8766/stats` shows the counts. `.env.example` holds these settings: the fake fallback in use now, and Amazon Bedrock as the planned real one ([06 Overflow](docs/06-overflow.md#which-fallback)).

Settings (environment variables): `WORKER_URLS` (comma-separated, default `http://127.0.0.1:8000,http://127.0.0.1:8001`), `SERVED_MODEL` (default `texttinyllama`), `TOKENIZER` (default `TinyLlama/TinyLlama-1.1B-Chat-v1.0`), `KV_CAPACITY_TOKENS` (per worker, default `100000`, a placeholder until we read vLLM's startup log), `INTERACTIVE_TENANTS` (comma-separated, default `chat`; everyone else is batch) `MAX_IN_FLIGHT` (requests per worker at a time, default `16`), the `OVERFLOW_*` settings (off unless `OVERFLOW_BASE_URL` is set; see [06 Overflow](docs/06-overflow.md)), the `WARMUP_*` settings (on by default; see [07 Warmup](docs/07-warmup.md#settings)), and the `RAMP_*` settings (on by default; see [08 Ramp](docs/08-ramp.md#settings)). The gateway downloads the tokenizer (a few MB) from Hugging Face on first start.

If the venv is missing: `uv venv --python 3.12 && uv pip install -r requirements.txt`.

## Later: the real worker on EC2

Copy `cluster/baseline.sh` and `cluster/_common.sh` to EC2, activate `~/vllm-env`, stop any existing vLLM on port 8000 (`tmux kill-session -t vllm`), and run `bash baseline.sh`. It serves TinyLlama as `texttinyllama` on `127.0.0.1:8000`. Then tunnel from the Mac:

```bash
ssh -F ../week-5-hw/ssh_config -N -o ExitOnForwardFailure=yes -L 8000:127.0.0.1:8000 class5
```

That is one worker; the second (port 8001, with the GPU memory split between the two) is the next EC2 step. Until then, set `WORKER_URLS=http://127.0.0.1:8000`. The gateway and curl stay the same. Not yet run with the new gateway.

## Credit

Adapted from the instructor's [jigglypuff-code](https://github.com/goabiaryan/jigglypuff-code): Class 5 at [`2576ad3`](https://github.com/goabiaryan/jigglypuff-code/tree/2576ad3b22917d5e645ed35c0cc3e1ae61ea0eef/class5) (gateway forwarding, worker scripts) and Class 6 at [`1b1284a`](https://github.com/goabiaryan/jigglypuff-code/tree/1b1284a3f26f6cae7a6c65bc7f31cab45f6f7f58/class6) (guard, admission rules and shed codes, load score, `/metrics` parsing, overflow), and Class 7 at the same commit (metric names, dashboard helpers).
