# How the gateway works

These pages explain what each part of the gateway does and why it was built that way. [`DESIGN.md`](../DESIGN.md) is the one-page summary; start there if you only read one thing.

| Page | Covers |
|---|---|
| [01 Request path](01-request-path.md) | One request end to end, and which file handles each step |
| [02 Guard](02-guard.md) | Rejecting malformed or oversized requests before they cost anything |
| [03 Admission](03-admission.md) | Refusing requests that are too long, over budget, or arrive when no worker has numbers; and the worker checks the queue uses |
| [04 Routing](04-routing.md) | Choosing between the two workers |
| [05 Priority queue](05-priority-queue.md) | Holding requests until a worker can take them, most urgent first |
| [06 Overflow](06-overflow.md) | Sending requests we'd refuse for load to a fallback model, within spend caps |
| [07 Warmup](07-warmup.md) | Declaring a worker warm only once its time to first token has settled, and noticing a restart |
| [08 Ramp](08-ramp.md) | Giving a worker that has just come back 4 slots, then 8, then 16, while its time to first token holds |
| [09 Metrics and dashboards](09-metrics.md) | What the gateway's `/metrics` counts, what Prometheus reads, and the four Grafana dashboards |
| [10 Alerts](10-alerts.md) | The four alerts that page (gateway down, worker not ready, interactive refused, interactive slow), the one ticket (capped ramp), and what we chose not to alert on |

Not built yet: the RAG app that drives traffic, and the second vLLM worker on EC2. Each gets a page when it lands.

## The request path

```mermaid
flowchart TD
    C["Client: POST /v1/chat/completions"] --> J{"JSON object?"}
    J -- no --> R0["400 bad_json"]
    J -- yes --> G{"Guard"}
    G -- fails --> R1["400 model_not_allowed, no_messages,<br/>stream_not_supported, n_not_supported,<br/>bad_max_tokens, prompt_too_long, empty_prompt"]
    G -- ok --> T["Count prompt tokens<br/>TinyLlama chat template"]
    T --> A{"Admission<br/>request rules"}
    A -- fails --> R2["400 too_long_for_model<br/>429 tenant_tokens"]
    A -- "503 no_signal, warming_up" --> O
    A -- ok --> Q["Priority line<br/>earliest deadline first"]
    Q -- dropped --> R4["429 deadline_unmeetable"]
    Q -- "503 queue_full, queue_timeout, no_signal, warming_up;<br/>interactive after 2 s: queue_wait" --> O
    Q --> P{"Pick a warm worker with a free slot<br/>(fewer slots while it ramps)<br/>that passes the worker rules"}
    P -- none yet --> Q
    P -- found --> F["Forward to worker-0 or worker-1"]
    F -- worker fails --> R3["502 worker_error<br/>504 worker_timeout"]
    F -- "502 worker_unreachable" --> O
    F -- answer --> OK["Worker's answer + X-Worker, X-Queue-Ms"]
    O{"Overflow on,<br/>under its caps?"} -- yes --> FB["Fallback model: X-Via overflow"]
    O -- "no, or it fails" --> R5["The local refusal + X-Overflow"]
    M["Background: read each worker's /metrics every second"] -.-> P
    W["Background: warm up cold workers<br/>with practice requests"] -.-> P
    W -.-> A
    RA["Background: ramp a returning worker<br/>4, 8, 16 slots while its<br/>time to first token holds"] -.-> P
```

Every rejection has the same body, `{"error": {"type": <reason>, "message": ...}}`, 429 and 503 answers carry a `Retry-After` header (except `deadline_unmeetable`), every refusal we make carries its reason in `X-Reason`, and every answer carries `X-Via: local` or `overflow`. `GET /metrics` counts every answer by stage and reason ([09](09-metrics.md)).

## Where the code came from

Much of the logic is adapted from the instructor's course repo, [jigglypuff-code](https://github.com/goabiaryan/jigglypuff-code), Class 5 at `2576ad3` and Class 6 at `1b1284a`. Each page says which function a piece came from and what we changed. Each module's docstring has the same list.
