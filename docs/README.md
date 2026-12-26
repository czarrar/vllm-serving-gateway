# How the gateway works

These pages explain what each part of the gateway does and why it was built that way. [`DESIGN.md`](../DESIGN.md) is the one-page summary; start there if you only read one thing.

| Page | Covers |
|---|---|
| [01 Request path](01-request-path.md) | One request end to end, and which file handles each step |
| [02 Guard](02-guard.md) | Rejecting malformed or oversized requests before they cost anything |
| [03 Admission](03-admission.md) | Saying no when a tenant is over budget or the picked worker is too busy |
| [04 Routing](04-routing.md) | Choosing between the two workers |

Not built yet: priority queue, overflow (sending requests we'd shed to a second, fallback model), warmup, Prometheus and Grafana, and the second vLLM worker on EC2. Each gets a page when it lands.

## The request path

```mermaid
flowchart TD
    C["Client: POST /v1/chat/completions"] --> J{"JSON object?"}
    J -- no --> R0["400 bad_json"]
    J -- yes --> G{"Guard"}
    G -- fails --> R1["400 model_not_allowed, no_messages,<br/>stream_not_supported, bad_max_tokens,<br/>prompt_too_long, empty_prompt"]
    G -- ok --> T["Count prompt tokens<br/>TinyLlama chat template"]
    T --> P["Router picks a worker<br/>least-loaded with fresh numbers"]
    P --> A{"Admission"}
    A -- fails --> R2["400 too_long_for_model<br/>429 tenant_tokens, deadline_unmeetable<br/>503 no_signal, kv_pressure,<br/>queue_depth, no_headroom"]
    A -- ok --> F["Forward to worker-0 or worker-1"]
    F -- worker fails --> R3["502 worker_unreachable, worker_error<br/>504 worker_timeout"]
    F -- answer --> OK["Worker's answer + X-Worker header"]
    M["Background: read each worker's /metrics every second"] -.-> P
```

Every rejection has the same body, `{"error": {"type": <reason>, "message": ...}}`, and 429 and 503 answers carry a `Retry-After` header (except `deadline_unmeetable`).

## Where the code came from

Much of the logic is adapted from the instructor's course repo, [jigglypuff-code](https://github.com/goabiaryan/jigglypuff-code), Class 5 at `2576ad3` and Class 6 at `1b1284a`. Each page says which function a piece came from and what we changed. Each module's docstring has the same list.
