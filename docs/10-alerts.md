# 10 Alerts

`monitoring/alerts.yml` (the rules), `monitoring/alerts_test.yml` (their unit tests). Part 8 asks for "four production alerts you would set". These are ours: four that page someone, plus one that opens a ticket. Prometheus checks them every 5 s against the metrics in [09](09-metrics.md).

## The four pages and the ticket

| Alert | Fires when | For | Why |
|---|---|---|---|
| `GatewayDown` | Prometheus can't scrape the gateway (`up{job="gateway"} == 0`) | 1 min | Nobody gets an answer. And every other rule here reads the gateway's metrics, so without this one an outage would be silent |
| `WorkerNotReady`, per worker | The gateway has marked the worker not ready, i.e. no fresh numbers or not warm (`gateway_worker_ready == 0`) | 5 min | A worker the gateway won't use is lost capacity. A restart (load the weights, warm up) should finish well inside 5 minutes, so a restart doesn't page; a worker stuck cold or unreachable does |
| `InteractiveRefused` | Over 5% of interactive answers in the last 5 minutes were refused or failed: any 5xx, or 429 `deadline_unmeetable`. Needs at least 30 interactive answers in the window | 2 min | What a chat user feels. Mostly capacity refusals (503s, `deadline_unmeetable`), but a worker's own 5xx, a worker timeout and a gateway crash (500 `gateway_error`) count too: the user got no answer either way. Counted as answered: an overflow answer (a 200). Left out of both sides of the share: 400s (the client's own bad request), 429 `tenant_tokens` (a budget doing its job, and a tenant hammering past it would otherwise hide real refusals), 499 (the client left). A worker's other 4xx (say 422) counts as answered |
| `InteractiveSlow` | Interactive p95 time to answer, over 5 minutes, above 8 s (`gateway_request_seconds`, 200s, local or overflow). Same 30-answer floor | 5 min | The interactive budget is 10 s from arrival to answer. Over 8 s, the slow end is near or past it |
| `RampCapped` (ticket), per worker | A worker's ramp stopped short of full slots (`gateway_ramp_capped == 1`) | 1 min | The worker still serves, with fewer slots, until it next restarts. Not urgent, but someone should find out why its time to first token got worse as its slots grew ([08](08-ramp.md)) |

Two of these, `InteractiveRefused` and `InteractiveSlow`, are about what users see; they fire whatever the cause (a worker down, a burst of traffic, a slow GPU, overflow failing). `GatewayDown` and `WorkerNotReady` name the part to fix. The ticket comes from our own ramp.

## What doesn't alert, and why

| Not an alert | Why |
|---|---|
| Batch refusals | Shedding batch to keep interactive within budget is the line doing its job. The instructor makes the same call in Class 8: "Shed traffic is the gateway doing its job. There is no alert on `orch_shed_total`." They show on the Gateway dashboard |
| A tenant over its budget (429 `tenant_tokens`) | Our policy working, and about one client, not the service |
| Overflow failing, paused or out of calls | When it matters, interactive users get refused and `InteractiveRefused` fires. On its own (workers fine, nothing needs overflow) it is a dashboard item |
| KV cache full, preemptions, vLLM's own queue | Causes, not symptoms. The line stops sending to a worker over 90% KV; if KV still hurts, it shows up as slow or refused answers. They are on the vLLM dashboard for finding the cause |
| vLLM's own scrape down (`up{job="vllm"}`) | `WorkerNotReady` covers it from the gateway's side, which is what decides traffic |
| GPU errors, node health | For the EC2 run. The instructor's Class 8 rules (`GpuXid`, `NodeNotReady`, `PodCrashLooping`) assume DCGM and Kubernetes; on one EC2 box, `GpuXid` from the DCGM exporter is the one worth adding |

## Decisions

| Decision | Chosen | Not chosen | Why |
|---|---|---|---|
| What to page on | Two symptoms (refused, slow) and two broken parts (gateway, worker) | One alert per cause (KV, preemptions, overflow, stale numbers) | A page should mean users are hurt, or soon will be, and say where to look. Causes are many and each one shows up in the two symptom alerts |
| Interactive only | Refused and slow alerts look at interactive traffic | All traffic | Batch can wait or be shed by design. An alert on all traffic would fire every time batch is shed, and stay quiet while a small interactive share fails |
| What counts as refused | 5xx and 429 `deadline_unmeetable`; overflow answers count as answered; 400, 499 and `tenant_tokens` left out of the share altogether | Every non-200 | 400s are the client's mistake and `tenant_tokens` is a budget doing its job. A refusal that overflow answered was not felt by the user |
| Windows and `for` | 5-minute windows; `for` 1 min (gateway), 2 min (refused), 5 min (worker, slow) | Shorter | A few seconds of refusals (a worker restarting, warmup at start) shouldn't page. The gateway being unreachable is urgent; slowness needs longer to tell from noise |
| A traffic floor | At least 30 interactive answers in 5 minutes for the refused and slow alerts | None | With almost no traffic, 1 refusal out of 3 is 33%. A test checks that 20 answers, half refused, stays quiet |
| p95 for slow | p95 over 8 s | p99 | At a few interactive answers a second, p99 over 5 minutes is a handful of requests. 8 s is a bucket edge in `gateway_request_seconds`, so the threshold isn't read from the middle of a bucket |
| Page or ticket | Severity label: `page` or `ticket` | All pages | A capped ramp needs a look, not someone woken up |
| Delivery | None: Prometheus evaluates the rules, they show on its `/alerts` page and on the Gateway dashboard | Alertmanager sending to Slack or a pager | As in the instructor's Class 8 setup (Alertmanager off). A class project has nobody on call; the rules and their tests are the deliverable |
| Thresholds tied to the code | A test reads the rules and checks them against the code: the slow limit is a bucket edge under the interactive budget, every label value exists, every status the gateway can give is either counted or left out on purpose | Numbers only in the YAML | If someone changes the budget, the buckets, or adds a 429 reason, a test fails until the alerts are updated |

## See them

With the stack up (`cd monitoring && docker compose up -d`, see [09](09-metrics.md#run-it)):

- Prometheus at http://127.0.0.1:9090/alerts: every rule, its state (inactive, pending, firing) and since when.
- The Gateway dashboard's top panel, "Alerts firing": a bar for each alert while it fires.

To run the rules' unit tests by hand (no local install; promtool is in the Prometheus image):

```bash
docker run --rm -v "$PWD/monitoring":/m:ro -w /m --entrypoint promtool \
  prom/prometheus:v3.17.0 test rules alerts_test.yml
```

## Known gaps

- **The numbers are guesses until EC2.** 5%, 8 s and the 5-minute restart allowance come from the budgets in the code, not from measured traffic. How long a real vLLM restart takes on the g5 box decides whether 5 minutes is right for `WorkerNotReady`.
- **Nothing is sent.** No Alertmanager, so an alert is only seen by someone looking at Prometheus or Grafana.
- **Prometheus itself is unwatched.** If Prometheus or the box goes down, nothing fires. Production would watch it from outside (a second Prometheus, or a dead man's switch: an always-firing alert whose silence pages).
- **While the gateway is down, the others go quiet,** since they read its metrics. `GatewayDown` covers that.
- **Slow counts only 200s.** A request dropped from the line at its deadline is a refusal, so slowness in the line shows as `InteractiveRefused`. Slowness at a worker shows as `InteractiveSlow`: a request already sent runs to its answer (or the 600 s forward timeout) and is still a 200. Both page.
- **No streaming yet,** so slow means slow to the full answer, not to the first token the user sees.
- **A gateway restart under load nearly pages** (see the live run): the first second's `warming_up` refusals sit in the 5-minute window.

## Tests

`monitoring/alerts_test.yml`, run by `promtool test rules`: each alert fires on made-up scrapes and only after its `for` (gateway unreachable from 60 s: pending at 1:50, firing at 2:30); a worker down for 4 minutes (a restart) doesn't fire and one down for good does, by name; 10% interactive refusals fire after 2 minutes, with the share in the summary, and so do `deadline_unmeetable` and a worker timeout; a tenant's 429 `tenant_tokens` at twice the other traffic doesn't hide 10% refused; 4% refused doesn't fire; batch refusals, 429 `tenant_tokens`, 400s, 499s and overflow answers don't; 20 answers in 5 minutes don't, half refused or all slow (the floors); interactive answers at 8 to 10 s fire after 5 minutes, at 6 to 8 s don't, and batch at 8 to 10 s doesn't; a capped ramp opens a ticket for that worker. Moving a threshold or a `for` either way makes one of these fail.

`tests/test_alerts.py`: four pages named as above and one ticket, each with a `for` and a summary; every metric in a rule is in the gateway's `/metrics`; the label values match the code; every status the gateway gives is 400, 429, 499 or 5xx, and the 429s are exactly `tenant_tokens` and `deadline_unmeetable`; the slow limit is a bucket edge under the interactive budget; `prometheus.yml` loads the file and the compose file mounts it; `promtool check rules` and `promtool test rules` pass (run in the Prometheus image, skipped without Docker).

## A live run

On the Mac, Prometheus and Grafana in Docker, two fake workers that take 0.2 s per request, and 40 clients sending without pause over 60 tenants (6 of them interactive) for 15 minutes. Outages in turn: one worker, then both, then the gateway. Alert states from Prometheus's `/api/v1/alerts`, read every 5 s (times ET):

| Time | What we did | What the alerts did |
|---|---|---|
| 15:18:32 | Start. The first second's requests are refused `503 warming_up` (495 of them) | `InteractiveRefused` pending at 15:18:39 (80% refused), back to inactive at 15:20:20 without firing |
| 15:19:32 | Stop worker-1 | worker-0 takes the traffic: 5 `502 worker_unreachable`, then all 200s. `WorkerNotReady worker-1` pending at 15:19:40, firing at 15:24:40 |
| 15:21:02 | Stop worker-0 too | Every request `503 no_signal`. `InteractiveRefused` pending at 15:21:10, firing at 15:23:10 (74%). `WorkerNotReady worker-0` pending at 15:21:10 |
| 15:24:47 | Start both workers | `WorkerNotReady` resolved for both at 15:25:00; worker-0's never fired (down 3 min 45 s) |
| 15:26:47 | Stop the gateway | `GatewayDown` pending at 15:26:55, firing at 15:27:55 |
| 15:28:17 | Start the gateway | `GatewayDown` resolved at 15:28:30. `InteractiveRefused` resolved at 15:29:51, once the outage had left its 5-minute window |
| 15:33:47 | End, all 200s | Nothing firing or pending |

Grafana reads the same firing alerts from `ALERTS{alertstate="firing"}`, which is what the "Alerts firing" panel draws. Not exercised live: `InteractiveSlow` (the fake workers answer in 0.2 s) and `RampCapped`; the promtool tests cover both. This run had the rule before the review fix that leaves `tenant_tokens` out of the share; it had no `tenant_tokens` refusals, so the result is the same.

Two things the run showed:

- **The startup burst came close to paging.** With traffic already arriving when the gateway starts, the `warming_up` refusals kept `InteractiveRefused` pending for 1 min 41 s of its 2. On the GPU, warming a real vLLM takes longer, so a gateway restart under load would page. For a planned restart, silence the alert first; otherwise hold clients off until warmup ends, or raise the `for`.
- **Resolving lags by the window.** `InteractiveRefused` stayed firing 5 minutes after the workers came back, since it looks at the last 5 minutes. Expected for a rate over a window; the dashboard shows recovery right away.
