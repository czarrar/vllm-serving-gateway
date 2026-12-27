# 09 Metrics and dashboards

`control/metrics.py` (`GET /metrics` on the gateway), `monitoring/` (Prometheus, Grafana and the dashboards). The assignment fails a design "without a live /metrics (or Grafana) scrape", and the presentation walks through the dashboards. This page says what the gateway counts, what each dashboard shows, and why.

## Two scrapes

Prometheus reads two kinds of `/metrics` every 5 s:

- **Each vLLM worker's:** the engine's own numbers (running and waiting requests, KV cache use, time to first token, tokens, preemptions). We don't copy these into the gateway; the dashboards read them from vLLM.
- **The gateway's:** our decisions. What we refused, where and why; who waited in our line and how long; what each worker was allowed (slots, ready, warm, ramp state); what overflow did.

`monitoring/prometheus.yml` gives each vLLM target a `worker` label (`worker-0` for port 8000, `worker-1` for 8001), the same names the gateway uses, so a panel can put a worker's slots next to its time to first token.

## What the gateway counts

**Every answer, once:** `gateway_answers_total`, labelled by

| Label | Values |
|---|---|
| `stage` | How far the request got: `guard` (bad body, wrong model, over the limits), `admit` (too long for the model, tenant budget, no numbers, no warm worker), `queue` (line full, dropped while waiting, client gone), `worker` (it was forwarded) |
| `reason` | `ok`; our refusal code, the same as the error body's `type` and the new `X-Reason` header; or `http_<status>` when a worker answered with an error |
| `code` | The HTTP status the client got |
| `via` | `local`, or `overflow` when the fallback answered instead |
| `priority` | `interactive` or `batch`, from the tenant |
| `worker` | Which worker it went to, or `none` |

One counter answers "what dies at guardrails vs admit vs queue" (by `stage`), "sheds by reason" (by `reason`), the success and failure rates (by `code`), and which worker got the traffic (by `worker`). An overflow answer is counted with `via="overflow"` under the stage and reason of the refusal it replaced, so "what overflowed, and why" is one query. A gateway crash (500) is counted as `reason="gateway_error"` before FastAPI answers. Every series that can happen exists at zero from the start (see Decisions).

**Two histograms:**
- `gateway_request_seconds`, arrival to answer, for 200s only, by `priority` and `via`. Refusals take about a millisecond and would drag every percentile down.
- `gateway_queue_seconds`, time in our line, by `priority` and how it left (`sent` to a worker, `dropped`, client `gone`). Interactive below batch here is the priority line working; this is where the p99 spread between them shows.

**Gauges, read when Prometheus scrapes,** from the same objects `/stats` reads:
- `gateway_queue_depth` by priority
- per worker: `gateway_worker_in_flight`, `gateway_worker_slots` (16, fewer while it ramps), `gateway_worker_ready` (fresh numbers and warm), `gateway_worker_reading_age_seconds` (age of its last vLLM reading), `gateway_worker_load` (the routing score)
- `gateway_warmup_state` and `gateway_ramp_state`, one series per worker and state, 1 for the current one; `gateway_ramp_capped`
- overflow: `gateway_overflow_sent_total`, `gateway_overflow_failed_total`, `gateway_overflow_skipped_total` by why (`off`, `total_cap`, `minute_cap`, `paused`), `gateway_overflow_calls_left`

## The dashboards

`monitoring/dashboards.py` writes four dashboards to `monitoring/grafana/dashboards/`, which Grafana loads into a folder called Gateway:

| Dashboard | Panels | Assignment item |
|---|---|---|
| Gateway: answers and refusals | answers per second, share 200, share overflow, overflow calls left; answers by status; not-ok answers (our refusals and workers' errors) by stage and by reason; overflow answered, skipped and failed; time to answer p50/p95/p99 by priority | Success and failures; gateway and admission, sheds by reason |
| Router and queue | traffic per worker; in flight vs slots; load score; our line's depth by priority; vLLM's waiting and running per worker; time in line p50/p99 by priority; requests that left the line without a worker; reading age; ready | Router; queue depth by pod |
| Warmup and ramp | each worker's warmup and ramp state over time; capped; ready; slots and in flight; vLLM's time to first token p95 and mean per worker; warm | The warmup proof; Part 5's ramp |
| vLLM workers | running and waiting; KV cache in use; preemptions; time to first token and between tokens; time waiting in vLLM and in total; prompt and generated tokens per second; prefix cache hit rate | vLLM |

Not here: Mooncake or another hop store (we don't hop KV) and pods, replicas or KEDA (we don't autoscale). GPU numbers (utilisation, memory, power from NVIDIA's DCGM exporter) are for the EC2 run.

## Decisions

| Decision | Chosen | Not chosen | Why |
|---|---|---|---|
| How refusals are counted | One counter for every answer, labelled by stage and reason | A counter per module (guard, admission, queue, overflow), or her `orch_shed_total{reason, code}` for refusals only | One place, in `chat_completions()`, sees every answer, so nothing is counted twice or missed, and refusals and successes add up to the total. Her sheds are our answers with `code >= 400`; ours also says which stage refused |
| Where the stage comes from | `serve()` sets it as the request moves on (guard, admit, queue, worker) | Working it out from the reason | `no_signal` and `warming_up` can come from admission or from the line; where the request was when it ended is unambiguous |
| How the reason reaches the counter | An `X-Reason` header on every refusal we make, as in the error body | Parsing the error body | Free to read, and a client or `curl -i` sees it too. A worker's own error has no header, so it shows as `http_<status>` |
| Series that haven't happened yet | Made at zero when the gateway starts, for every stage, reason, code, priority and worker that can occur (`known_answers()`, 80 series with two workers), and every reason overflow can skip a call | Created on the first answer of each kind | Prometheus only sees a series from its first scrape, and `rate()` and `increase()` count from there, so the first answers of a kind vanish. The first live run lost a burst of 360 `503 warming_up` at startup this way (the load script counted them; every panel showed none). A test checks that every answer the tests produce lands on a series made at start |
| Tenant as a label | No | `tenant` on every answer | The tenant comes from a client header, so any client could make as many series as it likes and slow Prometheus. Budget refusals still show as `reason="tenant_tokens"`. Per-tenant use belongs in logs |
| Live gauges | Read from the gateway's objects at scrape time | Update a gauge wherever the value changes | No second copy that can drift from what the gateway actually uses, and no change to the line, warmup or ramp code |
| vLLM's numbers | Scraped from vLLM directly | Re-exported by the gateway | Prometheus already reads vLLM; a copy would be up to a second older and could disagree |
| Library | `prometheus_client`, one registry per app | Her hand-written text format | Correct escaping and histogram output for free; one registry per app lets the tests build many gateways |
| Scrape interval | 5 s | Her 15 s | A ramp step is 10 s; a 1-minute rate gets 12 points instead of 4 |
| Dashboards | Generated from Python, checked by a test | Hand-edited JSON | Her Class 7 approach. A test fails if the JSON on disk is stale or a panel asks for a metric nobody exports |
| Where it runs | `docker compose` in `monitoring/`, both ports on 127.0.0.1; on Linux, host networking (`docker-compose.linux.yml`) | Kubernetes with her Helm values (Class 6 and 7) | We run two workers on one EC2 box, not a cluster; compose is her Class 5 layout. Localhost only, since Grafana's login is admin / admin |

## Run it

From `final-project/`, start the workers and gateway as in the [README](../README.md#run-it-on-your-mac), then:

```bash
cd monitoring && docker compose up -d
```

Grafana is at http://127.0.0.1:3000 (admin / admin), dashboards in the Gateway folder. Prometheus is at http://127.0.0.1:9090. `curl -s http://127.0.0.1:8766/metrics` shows the gateway's own numbers. On Linux (the EC2 box) add the override, which puts both containers on the host's network so Prometheus can reach services bound to 127.0.0.1: `docker compose -f docker-compose.yml -f docker-compose.linux.yml up -d`. `docker compose down` stops both; Prometheus keeps its data in the container, so `down` loses it, `stop` doesn't.

After editing a panel in `monitoring/dashboards.py`, run `.venv/bin/python -m monitoring.dashboards`; Grafana picks up the new JSON within 10 s.

## Known gaps

- **Run only against the fake workers.** They export three of vLLM's gauges and the time-to-first-token histogram, so most of the vLLM dashboard is empty on the Mac.
- **No alerts yet.** Part 8 asks for four; candidates are in the panels (a capped ramp, no ready worker, refusals over a share of answers, interactive p99 in line over its budget). They come with the EC2 run.
- **Percentiles are bucket-bound.** `histogram_quantile()` interpolates inside a bucket, so a p99 near a bucket edge can be off by the bucket's width (see [08 Ramp](08-ramp.md#reading-p95-from-vllms-buckets) for vLLM's).
- **Counters start at zero when the gateway restarts.** `rate()` and `increase()` handle that; a raw counter panel would drop.
- **The Linux override is untested.** Only the Mac setup (Docker Desktop) has run; the override is for the EC2 run.
- **Two places name the workers.** `WORKER_URLS` order gives the gateway's names (worker-0 is the first URL); `monitoring/prometheus.yml` gives vLLM's `worker` label by port. Change both together.
- **A cancelled request isn't counted** (the gateway shutting down mid-request).
- **Streaming:** the gateway doesn't stream yet, so time to first token comes only from vLLM, not from what the client saw.

## Tests

`tests/test_metrics.py`: a good answer counted at `worker` with its time and its time in line; guard refusals (wrong model, `n`, a body that isn't an object) at `guard`, with no time recorded; a budget refusal at `admit` with its priority; a full line at `queue`, with the line's depth, in flight and slots seen while it is full; an unreachable worker at `worker` with its name; a worker's own 500 as `http_500`; an overflow answer under the refusal it replaced, and a skipped one under its cap; a worker without numbers not ready and with no age; one warmup and one ramp state per worker; the tenant never in a label; a crash counted before the 500. Every answer series exists at zero before any request, every answer the tests produce lands on one of them (checked on each scrape), the guard's reasons match `control/guard.py`, and every reason has a status and a stage.

`tests/test_dashboards.py`: the JSON on disk is what the script writes; panels fit the grid without overlapping; every `gateway_` metric a panel uses is in the gateway's scrape and every `vllm:` metric is in vLLM 0.13's list.

## A live run

On the Mac, with Prometheus and Grafana in Docker: two fake workers that take 0.2 s per request, the gateway with `RAMP_STEP_S=2`, three bad requests (wrong model), then 40 clients sending without pause over 60 tenants (6 of them interactive) for 90 s. After 30 s worker-1 was stopped; 15 s later it came back slow (`MOCK_LOAD_S=0.1`, as in the [ramp's run](08-ramp.md#a-live-run)). Then, from Prometheus (this run was before the review fixes: buckets, the Linux file, panel names; the counts don't depend on them):

- **Targets:** the gateway and both workers `up`.
- **Refusals:** `503 warming_up` at `stage="admit"` during the first second, before warmup had finished. The load script saw 477; Prometheus counted about 119. The rest came before Prometheus's first scrape of the gateway, so they are the counter's starting value, which `increase()` doesn't count. In the first run, before the series were made at zero, it counted none (Decisions, above).
- **Traffic per worker, last minute:** worker-0 75.0 a second, worker-1 6.0 (slow, held at 4 to 8 slots).
- **Time in line, p99:** interactive 0.24 s, batch 0.49 s. The priority line at work.
- **vLLM's time to first token, p95 over 30 s:** worker-0 0.24 s, worker-1 0.98 s.
- **vLLM running:** worker-0 16, worker-1 4.

The Warmup and ramp dashboard showed the same story as the gateway's log: both workers `ramping` then `full`; worker-1 `full` until stopped, `waiting` while away, `cold`, `warming`, `warm` again, then `ramping`, with its slots going 4, 8, 4, 8; and `Ready` dropping to 0 for the 15 s it was gone. The gateway's log said the ramp stopped at 4 slots, capped, a few seconds before the run ended; a separate run showed it stays capped at 4.

That run found one bug, fixed above: a series created on its first answer misses the answers that created it. The first version of the ramp state panel, a table of the current state, showed nothing for a past time range; it is now a state timeline.
