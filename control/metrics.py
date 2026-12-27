"""The gateway's own Prometheus metrics, served at GET /metrics.

Prometheus reads two kinds of /metrics: each vLLM worker's (engine numbers:
running, waiting, KV use, time to first token) and this one (our decisions).
We don't copy vLLM's numbers here; the dashboards read them from vLLM.

Every answer is counted once, in gateway_answers_total, by:
- stage: how far the request got. guard (bad body, model, limits), admit
  (tenant budget, load, deadline), queue (line full, dropped while waiting,
  client gone), worker (it was forwarded)
- reason: "ok", our refusal code (the error body's `type`, also sent as
  X-Reason), or http_<status> when a worker answered with an error
- code: the HTTP status the client got
- via: local, or overflow when the fallback answered in its place; an
  overflow answer keeps the stage and reason of the refusal it replaced
- priority: interactive or batch, from the tenant
- worker: which worker it went to, or "none"
So one counter answers "what dies at guard vs admit vs queue", "sheds by
reason", "how much overflowed" and "which worker got the traffic".

Two histograms:
- gateway_request_seconds: arrival to answer, for 200s only (a refusal takes
  a millisecond and would hide the real latency), by priority and via
- gateway_queue_seconds: time in our line, by priority and how it left
  (sent, dropped, gone); interactive vs batch here is our priority at work

Read at scrape time, from the same objects /stats reads (no second copy):
- line: gateway_queue_depth by priority
- per worker: in flight, slots (the ramp's limit), ready (fresh numbers and
  warm), age of its last vLLM reading, load score, warmup and ramp state
- overflow: calls sent, failed, skipped by why, calls left under the total cap

Not counted: a request whose handler is cancelled (the gateway shutting down
mid-request); chat_completions() catches Exception, not cancellation.

Every answer series that can happen (except a worker's own http_<status>)
and every overflow skip reason is made at zero when the gateway starts
(known_answers(), SKIP_WHYS). Prometheus only sees a series from its first
scrape, so without that the first refusals of a kind would be its starting
value and never show in rate() or increase(): a burst of warming_up at
startup would be invisible.

Labels never carry the tenant name: it comes from a client header, so a
client could make as many series as it likes. Tenant budget refusals still
show as reason="tenant_tokens".

The instructor's Class 7 gateway (class7/gateway/metrics.py) writes the text
format by hand and names its metrics orch_*. Ours uses prometheus_client and
one registry per app, so tests can build as many gateways as they need.
Her orch_shed_total{reason, code} is our gateway_answers_total with code >= 400.
"""

from __future__ import annotations

import time
from collections.abc import Iterator

from prometheus_client import CollectorRegistry, Counter, Histogram, disable_created_metrics
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily
from prometheus_client.exposition import CONTENT_TYPE_LATEST, generate_latest
from prometheus_client.registry import Collector

from control import admission, overflow, ramp, routing, scheduler, warmup

STAGES = ("guard", "admit", "queue", "worker")
GUARD_REASONS = ("bad_json", "model_not_allowed", "no_messages", "stream_not_supported", "n_not_supported",
                 "bad_max_tokens", "prompt_too_long", "empty_prompt")
# Where each refusal can happen (control/gateway.py, serve()).
STAGE_REASONS = {
    "guard": GUARD_REASONS,
    "admit": ("too_long_for_model", "tenant_tokens", "no_signal", "warming_up"),
    "queue": ("queue_full", "queue_timeout", "queue_wait", "deadline_unmeetable", "no_signal", "warming_up",
              "client_gone"),
    "worker": ("worker_unreachable", "worker_timeout", "worker_error"),
}
STATUS = {
    **{r: 400 for r in GUARD_REASONS},
    **{r: status for r, (status, _) in admission.SHED_HTTP.items()},
    "client_gone": 499, "worker_unreachable": 502, "worker_timeout": 504, "worker_error": 502,
    "gateway_error": 500,
}
CRASH = "gateway_error"
SKIP_WHYS = ("off", "total_cap", "minute_cap", "paused")  # Overflow.blocked()  # an exception in the gateway; FastAPI answers 500
NO_WORKER = "none"
# Interactive requests have 10 s, batch 30 s (scheduler.BUDGET_S): enough
# buckets under each budget to read a p95 and p99.
REQUEST_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 3, 4, 6, 8, 10, 15, 20, 30, 60)
# Drops happen just past a deadline (10 s, 30 s), so 15 and 40 catch them.
QUEUE_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 10, 15, 20, 30, 40)
WARMUP_STATES = (warmup.COLD, warmup.WARMING, warmup.WARM)
RAMP_STATES = (ramp.OFF, ramp.WAITING, ramp.RAMPING, ramp.FULL, ramp.CAPPED)

__all__ = ["CONTENT_TYPE_LATEST", "Metrics", "reason_of"]

# No *_created series (one per counter and histogram, holding its start time):
# they double the series count and no panel reads them.
disable_created_metrics()


def known_answers(workers: list[str]) -> Iterator[tuple[str, str, str, str, str, str]]:
    """Every (stage, reason, code, via, priority, worker) an answer can have,
    except a worker's own error status (http_<status>)."""
    for priority in (scheduler.INTERACTIVE, scheduler.BATCH):
        for stage, reasons in STAGE_REASONS.items():
            at = workers if stage == "worker" else [NO_WORKER]
            for reason in (*reasons, CRASH):  # a crash can happen at any stage
                if reason == "queue_wait" and priority == scheduler.BATCH:
                    continue  # only interactive requests leave the line early
                for worker in at:
                    yield stage, reason, str(STATUS[reason]), "local", priority, worker
                    if reason in overflow.LEAVE_REASONS:
                        yield stage, reason, "200", "overflow", priority, worker
        for worker in workers:
            yield "worker", "ok", "200", "local", priority, worker


def reason_of(status: int, reason_header: str | None) -> str:
    """The answer's reason label: "ok", our refusal code, or http_<status>."""
    if reason_header:
        return reason_header
    return "ok" if status < 400 else f"http_{status}"


class Metrics:
    def __init__(self, state) -> None:
        """`state` is app.state: workers, scheduler, warmup, ramp and overflow are
        read from it at scrape time, so tests that swap them keep working."""
        self.registry = CollectorRegistry()
        self.answers = Counter(
            "gateway_answers", "Answers sent to clients, by where the request ended and why",
            ["stage", "reason", "code", "via", "priority", "worker"], registry=self.registry,
        )
        self.request_seconds = Histogram(
            "gateway_request_seconds", "Arrival to answer for 200s, seconds",
            ["priority", "via"], buckets=REQUEST_BUCKETS, registry=self.registry,
        )
        self.queue_seconds = Histogram(
            "gateway_queue_seconds", "Time in the gateway's line, seconds, by how it left",
            ["priority", "left"], buckets=QUEUE_BUCKETS, registry=self.registry,
        )
        for labels in known_answers([w.name for w in state.workers]):
            self.answers.labels(*labels)
        for priority in (scheduler.INTERACTIVE, scheduler.BATCH):
            for via in ("local", "overflow"):
                self.request_seconds.labels(priority, via)
            for left in ("sent", "dropped", "gone"):
                self.queue_seconds.labels(priority, left)
        self.registry.register(_Live(state))

    def answer(self, *, stage: str, reason: str, code: int, via: str, priority: str,
               worker: str | None, seconds: float) -> None:
        self.answers.labels(stage, reason, str(code), via, priority, worker or NO_WORKER).inc()
        if code == 200:
            self.request_seconds.labels(priority, via).observe(seconds)

    def queued(self, priority: str, left: str, seconds: float) -> None:
        """A request left the line: sent (to a worker), dropped, or gone (client left)."""
        self.queue_seconds.labels(priority, left).observe(max(0.0, seconds))

    def render(self) -> bytes:
        return generate_latest(self.registry)


class _Live(Collector):
    """Gauges read from the gateway's objects each time Prometheus scrapes."""

    def __init__(self, state) -> None:
        self.state = state

    def collect(self) -> Iterator:
        s = self.state
        now = time.time()
        workers: list[routing.Worker] = s.workers
        line: scheduler.Scheduler = s.scheduler

        depth = GaugeMetricFamily("gateway_queue_depth", "Requests waiting in the line", labels=["priority"])
        for p in (scheduler.INTERACTIVE, scheduler.BATCH):
            depth.add_metric([p], sum(1 for t in line.waiting if t.priority == p))
        yield depth

        ready = {w.name for w in routing.ready(workers, now)}
        in_flight = GaugeMetricFamily("gateway_worker_in_flight", "Requests sent to the worker, answer not back", labels=["worker"])
        slots = GaugeMetricFamily("gateway_worker_slots", "Requests the worker may have at once (the ramp's limit)", labels=["worker"])
        up = GaugeMetricFamily("gateway_worker_ready", "1 if the worker may get traffic: fresh numbers and warm", labels=["worker"])
        age = GaugeMetricFamily("gateway_worker_reading_age_seconds", "Age of the last vLLM /metrics reading", labels=["worker"])
        load = GaugeMetricFamily("gateway_worker_load", "Routing load score: batch share + KV share", labels=["worker"])
        for w in workers:
            in_flight.add_metric([w.name], w.in_flight)
            slots.add_metric([w.name], line.slots(w))
            up.add_metric([w.name], 1 if w.name in ready else 0)
            if w.state is not None:  # no reading: no sample, so the panel shows a gap
                age.add_metric([w.name], max(0.0, now - w.state.measured_at))
                load.add_metric([w.name], routing.load(w))
        yield from (in_flight, slots, up, age, load)

        yield _states("gateway_warmup_state", "Warmup state per worker (1 = current)",
                      WARMUP_STATES, {n: r.state for n, r in s.warmup.records.items()})
        yield _states("gateway_ramp_state", "Ramp state per worker (1 = current)",
                      RAMP_STATES, {n: r.state for n, r in s.ramp.records.items()})
        capped = GaugeMetricFamily("gateway_ramp_capped", "1 if the ramp stopped short of full slots", labels=["worker"])
        for name, rec in s.ramp.records.items():
            capped.add_metric([name], 1 if rec.capped else 0)
        yield capped

        o = s.overflow
        yield CounterMetricFamily("gateway_overflow_sent", "Calls taken under the fallback's caps", value=o.sent)
        yield CounterMetricFamily("gateway_overflow_failed", "Fallback calls that failed (local refusal sent instead)", value=o.errors)
        skipped = CounterMetricFamily("gateway_overflow_skipped", "Refusals that could have left but didn't, by why", labels=["why"])
        for why in sorted({*SKIP_WHYS, *o.skipped}):  # at zero from the start, as the answers are
            skipped.add_metric([why], o.skipped.get(why, 0))
        yield skipped
        left = GaugeMetricFamily("gateway_overflow_calls_left", "Fallback calls left under the total cap")
        left.add_metric([], max(0, o.settings.max_requests - o.sent))
        yield left


def _states(name: str, doc: str, states: tuple[str, ...], current: dict[str, str]) -> GaugeMetricFamily:
    """One series per worker and state, 1 for the current one, so a panel can
    show each worker's state over time."""
    family = GaugeMetricFamily(name, doc, labels=["worker", "state"])
    for worker, now_in in current.items():
        for st in states:
            family.add_metric([worker, st], 1 if st == now_in else 0)
    return family
