"""Write the Grafana dashboards as JSON, from one list of panels per dashboard.

    .venv/bin/python -m monitoring.dashboards

writes monitoring/grafana/dashboards/*.json, which Grafana loads at start
(and re-reads every 10 s). Edit the panels here, not the JSON;
tests/test_dashboards.py fails if the two differ, or if a panel names a
metric that neither the gateway nor vLLM exports.

Four dashboards, for the assignment's "walk us through the dashboards":
- gateway: alerts firing, success and failures, refusals by stage and
  reason, overflow, latency by priority
- router: traffic per worker, in flight vs slots, our line vs vLLM's queue,
  time in line by priority
- warmup-ramp: which workers may take traffic, their slots, and the time to
  first token the ramp decides on
- vllm: each engine's batch, KV cache, latency, tokens and preemptions

Rates use 1-minute windows (12 scrapes at 5 s). Percentiles come from
histogram buckets, so they are only as fine as the buckets.

Panel helpers adapted from the instructor's Class 7 observability/dashboards.py
(_target(), _panel(), _dash(), write_dashboards()). Ours lays panels out in
rows of a fixed width, so a panel's position isn't typed by hand.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

PROM = {"type": "prometheus", "uid": "prometheus"}
OUT = Path(__file__).parent / "grafana" / "dashboards"
RATE = "1m"
WIDTH = 24  # Grafana's grid width


@dataclass
class Panel:
    title: str
    queries: list[tuple[str, str]]  # (PromQL, legend)
    kind: str = "timeseries"
    unit: str = ""
    w: int = 12
    h: int = 8
    instant: bool = False           # tables and current-value stats
    description: str = ""
    extra: dict = field(default_factory=dict)


def q(expr: str, legend: str = "") -> tuple[str, str]:
    return (expr, legend)


def quantile(p: float, metric: str, by: str, where: str = "", window: str = RATE) -> str:
    sel = f"{{{where}}}" if where else ""
    return f"histogram_quantile({p}, sum by (le, {by}) (rate({metric}_bucket{sel}[{window}])))"


def _panel(pid: int, p: Panel, x: int, y: int) -> dict:
    targets = []
    for i, (expr, legend) in enumerate(p.queries):
        t = {"datasource": PROM, "expr": expr, "refId": chr(ord("A") + i)}
        if legend:
            t["legendFormat"] = legend
        if p.instant:
            t["instant"], t["range"] = True, False
            if p.kind == "table":
                t["format"] = "table"
        targets.append(t)
    panel = {
        "id": pid, "type": p.kind, "title": p.title, "datasource": PROM, "targets": targets,
        "gridPos": {"x": x, "y": y, "w": p.w, "h": p.h},
        "fieldConfig": {"defaults": {"unit": p.unit} if p.unit else {}, "overrides": []},
        "options": {},
    }
    if p.description:
        panel["description"] = p.description
    if p.kind == "timeseries":
        panel["options"] = {"legend": {"displayMode": "table", "placement": "bottom", "calcs": ["lastNotNull", "max"]}}
    if p.kind == "table":
        panel["transformations"] = [{"id": "organize", "options": {"excludeByName": {"Time": True, "Value": True, "__name__": True, "job": True, "instance": True}}}]
    panel.update(p.extra)
    return panel


def _dash(uid: str, title: str, description: str, panels: list[Panel]) -> dict:
    out, x, y, row_h = [], 0, 0, 0
    for pid, p in enumerate(panels, start=1):
        if x + p.w > WIDTH:
            x, y, row_h = 0, y + row_h, 0
        out.append(_panel(pid, p, x, y))
        x, row_h = x + p.w, max(row_h, p.h)
    return {
        "uid": uid, "title": title, "description": description, "tags": ["gateway"],
        "editable": True, "schemaVersion": 39, "version": 1, "refresh": "5s",
        "time": {"from": "now-15m", "to": "now"}, "timezone": "browser",
        "panels": out, "templating": {"list": []}, "annotations": {"list": []},
    }


def gateway() -> dict:
    answers = "gateway_answers_total"
    total = f"sum(rate({answers}[{RATE}]))"
    return _dash("gw-gateway", "Gateway: answers and refusals",
                 "Every answer once, by how far the request got (guard, admit, queue, worker) and why.", [
        Panel("Alerts firing", [q(f"ALERTS{{alertstate=\"firing\"}}", "{{alertname}} {{worker}}")],
              kind="state-timeline", w=24, h=4,
              description="Rules in monitoring/alerts.yml; a bar while one fires. Pending ones are at Prometheus /alerts.",
              extra={"options": {"showValue": "never", "mergeValues": True, "rowHeight": 0.8,
                                 "legend": {"showLegend": False}},
                     "fieldConfig": {"defaults": {"noValue": "Nothing firing"}, "overrides": []}}),
        Panel("Answers / s", [q(total)], kind="stat", w=6, h=4),
        Panel("Answered 200", [q(f'sum(rate({answers}{{code="200"}}[{RATE}])) / {total}')],
              kind="stat", unit="percentunit", w=6, h=4, description="Share of answers that were 200, local or overflow."),
        Panel("Answered by overflow", [q(f'sum(rate({answers}{{via="overflow"}}[{RATE}])) / {total}')],
              kind="stat", unit="percentunit", w=6, h=4),
        Panel("Overflow calls left", [q("gateway_overflow_calls_left")], kind="stat", w=6, h=4,
              description="Under the total cap (OVERFLOW_MAX_REQS)."),
        Panel("Answers / s by status", [q(f"sum by (code) (rate({answers}[{RATE}]))", "{{code}}")], unit="reqps"),
        Panel("Not ok / s, by stage",
              [q(f'sum by (stage, via) (rate({answers}{{reason!="ok"}}[{RATE}]))', "{{stage}} {{via}}")], unit="reqps",
              description="Our refusals and workers' own errors. via=overflow: refused here, then answered by the fallback."),
        Panel("Not ok / s by reason",
              [q(f'sum by (stage, reason, code) (rate({answers}{{reason!="ok"}}[{RATE}]))', "{{stage}} {{reason}} {{code}}")],
              unit="reqps", w=16),
        Panel("Not ok in range, by reason",
              [q(f'sort_desc(sum by (reason) (increase({answers}{{reason!="ok"}}[$__range])))', "{{reason}}")],
              kind="bargauge", w=8, instant=True),
        Panel("Overflow / s", [
            q(f'sum by (reason) (rate({answers}{{via="overflow"}}[{RATE}]))', "answered: {{reason}}"),
            q(f'sum by (why) (rate(gateway_overflow_skipped_total{{why!="off"}}[{RATE}]))', "skipped: {{why}}"),
            q(f"rate(gateway_overflow_failed_total[{RATE}])", "fallback failed"),
        ], unit="reqps", description="Answered: the refusal each overflow answer replaced. Skipped: could have left, didn't."),
        Panel("Time to answer (200s, local)", [
            q(quantile(0.5, "gateway_request_seconds", "priority", 'via="local"'), "p50 {{priority}}"),
            q(quantile(0.95, "gateway_request_seconds", "priority", 'via="local"'), "p95 {{priority}}"),
            q(quantile(0.99, "gateway_request_seconds", "priority", 'via="local"'), "p99 {{priority}}"),
        ], unit="s", description="Arrival at the gateway to answer. Budgets: interactive 10 s, batch 30 s."),
    ])


def router() -> dict:
    return _dash("gw-router", "Router and queue",
                 "Where requests went, how full each worker is, and who waited in our line.", [
        Panel("Sent to worker / s", [q(f'sum by (worker) (rate(gateway_answers_total{{worker!="none"}}[{RATE}]))', "{{worker}}")],
              unit="reqps", w=8),
        Panel("In flight vs slots", [
            q("gateway_worker_in_flight", "in flight {{worker}}"),
            q("gateway_worker_slots", "slots {{worker}}"),
        ], w=8, description="Slots: the most requests the line sends a worker at once (16, fewer while it ramps)."),
        Panel("Load score", [q("gateway_worker_load", "{{worker}}")], w=8,
              description="Routing picks the lowest: share of the batch in use + share of the KV cache in use."),
        Panel("Queue depth: our line, by priority", [q("gateway_queue_depth", "{{priority}}")]),
        Panel("Queue depth: vLLM, by worker", [
            q('vllm:num_requests_waiting', "waiting {{worker}}"),
            q('vllm:num_requests_running', "running {{worker}}"),
        ], description="Should stay near 0 waiting: the line holds requests so vLLM's first-come order doesn't decide."),
        Panel("Time in line (sent to a worker)", [
            q(quantile(0.5, "gateway_queue_seconds", "priority", 'left="sent"'), "p50 {{priority}}"),
            q(quantile(0.99, "gateway_queue_seconds", "priority", 'left="sent"'), "p99 {{priority}}"),
        ], unit="s", description="Interactive below batch is the priority line working (p99 spread)."),
        Panel("Left the line without a worker / s", [
            q(f'sum by (priority, left) (rate(gateway_queue_seconds_count{{left!="sent"}}[{RATE}]))', "{{left}} {{priority}}"),
            q(f'sum by (reason) (rate(gateway_answers_total{{stage="queue", reason!="ok"}}[{RATE}]))', "refused: {{reason}}"),
        ], unit="reqps"),
        Panel("Age of each worker's last vLLM reading", [q("gateway_worker_reading_age_seconds", "{{worker}}")], unit="s",
              description="Over 2 s and admission stops trusting it (STALE_S)."),
        Panel("Ready (fresh numbers and warm)", [q("gateway_worker_ready", "{{worker}}")],
              extra={"fieldConfig": {"defaults": {"min": 0, "max": 1}, "overrides": []}}),
    ])


def warmup_ramp() -> dict:
    ttft = "vllm:time_to_first_token_seconds"
    return _dash("gw-warmup-ramp", "Warmup and ramp",
                 "Which workers may take traffic, how many slots each has, and the time to first token behind it.", [
        Panel("Warmup and ramp state", [
            q("gateway_warmup_state == 1", "{{worker}} warmup: {{state}}"),
            q("gateway_ramp_state == 1", "{{worker}} ramp: {{state}}"),
        ], kind="state-timeline", w=20, h=8,
              description="One row per worker and state; a bar while the worker is in it. Works for any past range.",
              extra={"options": {"showValue": "never", "mergeValues": True, "rowHeight": 0.8,
                                 "legend": {"showLegend": False}}}),
        Panel("Ramp stopped short (capped)", [q("max(gateway_ramp_capped)")], kind="stat", w=4, h=8,
              description="1: a worker's ramp ended below full slots. Alert RampCapped (a ticket)."),
        Panel("Ready", [q("gateway_worker_ready", "{{worker}}")], w=12,
              extra={"fieldConfig": {"defaults": {"min": 0, "max": 1}, "overrides": []}}),
        Panel("Slots and in flight", [
            q("gateway_worker_slots", "slots {{worker}}"),
            q("gateway_worker_in_flight", "in flight {{worker}}"),
        ], w=12, description="A returning worker: 4, then 8, then 16 while its time to first token holds."),
        Panel("Time to first token, from vLLM", [
            q(quantile(0.95, ttft, "worker", window="30s"), "p95 {{worker}}"),
            q(f"sum by (worker) (rate({ttft}_sum[30s])) / sum by (worker) (rate({ttft}_count[30s]))", "mean {{worker}}"),
        ], unit="s", w=12, description="What the ramp reads. 30 s windows: about three ramp steps."),
        Panel("Warm", [q('gateway_warmup_state{state="warm"}', "{{worker}}")], w=12,
              extra={"fieldConfig": {"defaults": {"min": 0, "max": 1}, "overrides": []}}),
    ])


def vllm() -> dict:
    return _dash("gw-vllm", "vLLM workers", "Each engine's own numbers, read from its /metrics.", [
        Panel("Running and waiting", [
            q("vllm:num_requests_running", "running {{worker}}"),
            q("vllm:num_requests_waiting", "waiting {{worker}}"),
        ], w=8),
        Panel("KV cache in use", [q("vllm:kv_cache_usage_perc", "{{worker}}")], unit="percentunit", w=8,
              description="The line stops sending to a worker over 90%."),
        Panel("Preemptions / s", [q(f"sum by (worker) (rate(vllm:num_preemptions_total[{RATE}]))", "{{worker}}")], w=8,
              description="vLLM evicting a running request's KV to make room. Should be 0."),
        Panel("Time to first token", [
            q(quantile(0.5, "vllm:time_to_first_token_seconds", "worker"), "p50 {{worker}}"),
            q(quantile(0.95, "vllm:time_to_first_token_seconds", "worker"), "p95 {{worker}}"),
        ], unit="s", w=8),
        Panel("Time between tokens", [
            q(quantile(0.5, "vllm:inter_token_latency_seconds", "worker"), "p50 {{worker}}"),
            q(quantile(0.95, "vllm:inter_token_latency_seconds", "worker"), "p95 {{worker}}"),
        ], unit="s", w=8),
        Panel("Request time in vLLM", [
            q(quantile(0.95, "vllm:request_queue_time_seconds", "worker"), "p95 waiting {{worker}}"),
            q(quantile(0.95, "vllm:e2e_request_latency_seconds", "worker"), "p95 total {{worker}}"),
        ], unit="s", w=8),
        Panel("Tokens / s", [
            q(f"sum by (worker) (rate(vllm:prompt_tokens_total[{RATE}]))", "prompt {{worker}}"),
            q(f"sum by (worker) (rate(vllm:generation_tokens_total[{RATE}]))", "generated {{worker}}"),
        ]),
        Panel("Prefix cache hit rate", [
            q(f"sum by (worker) (rate(vllm:prefix_cache_hits_total[{RATE}])) / sum by (worker) (rate(vllm:prefix_cache_queries_total[{RATE}]))", "{{worker}}"),
        ], unit="percentunit", description="Share of prompt tokens found already in the KV cache."),
    ])


DASHBOARDS = {"gateway": gateway, "router": router, "warmup-ramp": warmup_ramp, "vllm": vllm}


def render(name: str) -> str:
    return json.dumps(DASHBOARDS[name](), indent=2) + "\n"


def write(dest: Path = OUT) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in DASHBOARDS:
        path = dest / f"{name}.json"
        path.write_text(render(name))
        paths.append(path)
    return paths


if __name__ == "__main__":
    for path in write():
        print(path)
