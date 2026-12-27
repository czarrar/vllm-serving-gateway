"""Ramp: a worker that has just come back gets a few slots, and more only
while its time to first token holds.

Warmup decides when a worker may get traffic; the ramp decides how much.
A worker that has just turned warm has only run practice requests, so the
gateway does not give it its full MAX_IN_FLIGHT (16) slots in the line at
once. This answers the assignment's Part 5 question: "After a worker
returns: slam it at 100%, or ramp while p99 holds?"

1. Start. Every worker starts with START_SLOTS (4) slots, and is set back
   to them once it has been out of ready (fresh numbers and warm) for more
   than RESTART_GAP_S (5 s): a restart, which warmup also catches, not one
   missed /metrics reading. The slots are cut while it is away, not when it
   returns, because the line fills a worker the moment warmup marks it
   warm, before the next ramp check. Its ramp starts when it is ready. A
   histogram whose counts go down (vLLM restarted, however quickly) starts
   it again too.
2. Measure. vLLM's /metrics has a histogram of time to first token,
   vllm:time_to_first_token_seconds (from the moment vLLM receives the
   request, so its own queue counts). The gateway reads it with the other
   gauges, and a step is what it added over at least STEP_S (10 s) and at
   least MIN_SAMPLES (20) first tokens. A step opens only once the worker
   has no more requests in flight than its slots, and from a /metrics
   reading taken after that, so it measures the current limit and not
   requests sent before it (at the start: under the old limit, or warmup's
   practice requests).
3. Decide, once per step, and only if the worker actually had all its slots
   in use at some point in the step; otherwise the step said nothing about
   the limit, and a new one starts. The first such step sets the baseline:
   p95 and mean time to first token at the starting slots. After that:
   - holds: p95 within HOLD_RATIO (1.5x) of the baseline or within
     HOLD_FLOOR_MS (50 ms) of it, or the mean within the same: double;
   - worse (both fail): halve, not below the start.
   The mean is exact (from the histogram's sum); p95 is read from coarse
   buckets, so a small change that crosses a bucket edge can look like a
   jump. Requiring both to fail stops that from halving a healthy worker.
4. Done. Once the slots reach the full limit the ramp is over: the worker
   gets the line's normal limit and the ramp only watches for a restart.
   After MAX_DECISIONS (8) decisions without getting there, the ramp stops
   at the most slots whose latest decision held (else the start), flagged
   `capped: true` in /stats for an alert, until the worker next returns.
   (A count that held once and failed later doesn't count.)
   A worker whose /metrics has no histogram can't be measured: after
   NO_HISTOGRAM_STEPS (3) step lengths without one it gets the full limit,
   also flagged.

p95, not p99: a step has 20 or more first tokens, and the p99 of 20
numbers is just the largest. vLLM's buckets are coarse (0.1, 0.25, 0.5,
0.75, 1, 2.5 s), and p95 is interpolated inside its bucket, as Prometheus's
histogram_quantile() does, so it can be off by up to the bucket's width.

Nothing like this is in the instructor's code (her Class 6 router has no
slow start). The idea is the same as slow start in load balancers and in
TCP: start small, grow while the measurements stay good, back off when they
don't, and grow only when the current limit was actually in use.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from control import routing
from control.routing import Histogram

START_SLOTS = 4          # warmup already ran four at once on this worker
STEP_S = 10.0
MIN_SAMPLES = 20         # first tokens in a step before it can decide
QUANTILE = 0.95
HOLD_RATIO = 1.5         # up to 1.5x the baseline still holds
HOLD_FLOOR_MS = 50.0     # or up to 50 ms more, for small numbers
MAX_DECISIONS = 8
NO_HISTOGRAM_STEPS = 3   # step lengths without a histogram before giving up on measuring
RESTART_GAP_S = 5.0      # out of ready longer than this: ramp again when it returns
CHECK_S = 1.0            # as often as /metrics is read
HISTORY = 10             # steps kept for /stats

OFF, WAITING, RAMPING, FULL, CAPPED = "off", "waiting", "ramping", "full", "capped"
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Settings:
    enabled: bool = True
    start_slots: int = START_SLOTS
    step_s: float = STEP_S

    @classmethod
    def from_env(cls, env: dict | None = None) -> "Settings":
        env = os.environ if env is None else env
        s = cls(
            enabled=env.get("RAMP", "1").strip().lower() not in ("0", "false", "no", "off"),
            start_slots=int(env.get("RAMP_START_SLOTS") or START_SLOTS),
            step_s=float(env.get("RAMP_STEP_S") or STEP_S),
        )
        if s.start_slots < 1:
            raise ValueError("RAMP_START_SLOTS must be at least 1")
        if not (math.isfinite(s.step_s) and s.step_s > 0):
            raise ValueError("RAMP_STEP_S must be a number above 0")
        return s


def since(before: Histogram, now: Histogram) -> Histogram | None:
    """What was added between two readings; None if a count went down or the
    buckets changed (vLLM restarted)."""
    if before.buckets.keys() != now.buckets.keys():
        return None
    added = {le: now.buckets[le] - before.buckets[le] for le in now.buckets}
    if any(v < 0 for v in added.values()):
        return None
    total = None if before.sum is None or now.sum is None else now.sum - before.sum
    if total is not None and total < 0:
        return None
    return Histogram(added, total)


def quantile_ms(q: float, buckets: dict[float, float]) -> float | None:
    """The q-th quantile of a Prometheus histogram (cumulative counts by upper
    bound, +Inf included), in milliseconds, interpolated inside the bucket it
    falls in, as histogram_quantile() does. Past the last finite bucket it is
    that bucket's upper bound. None if there are no samples."""
    total = buckets.get(math.inf, 0.0)
    if total <= 0:
        return None
    rank = q * total
    lower, below = 0.0, 0.0
    for le in sorted(buckets):
        count = buckets[le]
        if count >= rank:
            if math.isinf(le):
                return lower * 1000
            if count == below:  # only for q = 0
                return lower * 1000
            return (lower + (le - lower) * (rank - below) / (count - below)) * 1000
        lower, below = le, count
    return lower * 1000


def mean_ms(h: Histogram) -> float | None:
    return None if h.sum is None or h.count <= 0 else h.sum / h.count * 1000


def holds(baseline_ms: float, now_ms: float) -> bool:
    return now_ms <= baseline_ms * HOLD_RATIO or now_ms - baseline_ms <= HOLD_FLOOR_MS


@dataclass
class Record:
    """One worker's ramp, for /stats."""
    state: str = WAITING
    slots: int | None = None               # None: the line's full limit
    baseline_ms: float | None = None       # p95 at the starting slots
    baseline_mean_ms: float | None = None
    latest: dict[int, str] = field(default_factory=dict)  # slots -> latest decision there
    steps: list[dict] = field(default_factory=list)
    decisions: int = 0
    capped: bool = False
    times_ramped: int = 0
    note: str | None = None                # why the current step hasn't decided
    away_since: float | None = None        # first check that found it not ready
    last_seen: Histogram | None = None     # histogram at the last check, to spot a restart
    gate_at: float | None = None           # when in-flight first fit the slots
    no_hist_since: float | None = None
    window_at: float = 0.0
    window: Histogram | None = None        # histogram when the step began

    def view(self) -> dict:
        return {
            "state": self.state,
            "slots": self.slots,
            "baseline_p95_ms": None if self.baseline_ms is None else round(self.baseline_ms, 1),
            "baseline_mean_ms": None if self.baseline_mean_ms is None else round(self.baseline_mean_ms, 1),
            "steps": self.steps,
            "capped": self.capped,
            "times_ramped": self.times_ramped,
            "note": self.note,
        }


class Ramp:
    def __init__(self, settings: Settings, workers: list[routing.Worker], full: int,
                 clock: Callable[[], float] = time.time) -> None:
        self.settings = settings
        self.workers = workers
        self.full = full  # the line's per-worker limit (MAX_IN_FLIGHT)
        self.clock = clock
        self.records = {w.name: Record(state=WAITING if settings.enabled else OFF) for w in workers}
        for w in workers:  # limited from the start, so the first moment it is ready isn't a slam
            self.set_slots(w, self.first_slots() if settings.enabled else None)

    def first_slots(self) -> int | None:
        return None if self.settings.start_slots >= self.full else self.settings.start_slots

    def check(self, now: float | None = None) -> None:
        """One look at every worker: cut the slots of one that has been away,
        start a ramp for one that has just become ready or restarted, and
        take a step for each one ramping."""
        if not self.settings.enabled:
            return
        now = self.clock() if now is None else now
        ready = {id(w) for w in routing.ready(self.workers, now)}
        for w in self.workers:
            rec = self.records[w.name]
            if id(w) not in ready:
                if rec.away_since is None:
                    rec.away_since = now
                if now - rec.away_since > RESTART_GAP_S and rec.state != WAITING:
                    # Gone, not a missed reading: back to the starting slots now, so
                    # the line can't fill it in the moment it is ready again.
                    rec.state, rec.window, rec.note = WAITING, None, None
                    self.set_slots(w, self.first_slots())
                continue
            away, rec.away_since = rec.away_since, None
            restarted = False
            if w.ttft is not None:
                restarted = rec.last_seen is not None and since(rec.last_seen, w.ttft) is None
                rec.last_seen = w.ttft
            if rec.state == WAITING or restarted or (away is not None and now - away > RESTART_GAP_S):
                if restarted and rec.state != WAITING:
                    log.warning("%s time-to-first-token counts went down: restarted, ramping again", w.name)
                self.start(w, now)
            elif rec.state == RAMPING:
                self.step(w, now)

    def start(self, w: routing.Worker, now: float) -> None:
        rec = self.records[w.name]
        rec.state, rec.baseline_ms, rec.baseline_mean_ms, rec.latest = RAMPING, None, None, {}
        rec.steps, rec.decisions, rec.capped, rec.note = [], 0, False, None
        rec.window = rec.gate_at = rec.no_hist_since = None
        rec.times_ramped += 1
        self.set_slots(w, self.first_slots())
        if rec.slots is None:  # starts at the full limit: nothing to ramp
            self.finish(w, FULL)
            return
        log.info("%s ramping: %d slots", w.name, rec.slots)

    def step(self, w: routing.Worker, now: float) -> None:
        rec = self.records[w.name]
        if w.ttft is None:
            if rec.no_hist_since is None:
                rec.no_hist_since = now
            if now - rec.no_hist_since >= NO_HISTOGRAM_STEPS * self.settings.step_s:
                rec.capped = True
                log.warning("%s has no time-to-first-token histogram: full slots without a ramp", w.name)
                self.finish(w, FULL)
                rec.note = "no time-to-first-token histogram in /metrics: full slots, unmeasured"
            else:
                rec.note = "no time-to-first-token histogram in /metrics"
            return
        if rec.no_hist_since is not None:  # the histogram is back
            rec.no_hist_since, rec.note = None, None
        if rec.window is None:
            self.maybe_open(w, now)
            return
        if now - rec.window_at < self.settings.step_s:
            return
        added = since(rec.window, w.ttft)
        if added is None:  # check() normally catches this first
            self.start(w, now)
            return
        samples = int(added.count)
        if samples < MIN_SAMPLES:
            rec.note = f"waiting for {MIN_SAMPLES} first tokens ({samples} so far)"
            return
        p95, mean = quantile_ms(QUANTILE, added.buckets), mean_ms(added)
        row = {"slots": rec.slots, "p95_ms": round(p95, 1),
               "mean_ms": None if mean is None else round(mean, 1), "samples": samples}
        if w.peak_in_flight < rec.slots:  # the limit was never reached: says nothing about it
            self.note_step(rec, row, "unused")
            rec.window = rec.gate_at = None
            return
        if rec.baseline_ms is None:
            rec.baseline_ms, rec.baseline_mean_ms, outcome = p95, mean, "baseline"
        else:
            mean_holds = mean is not None and rec.baseline_mean_ms is not None and holds(rec.baseline_mean_ms, mean)
            outcome = "holds" if holds(rec.baseline_ms, p95) or mean_holds else "worse"
        rec.decisions += 1
        rec.latest[rec.slots] = outcome
        self.note_step(rec, row, outcome)
        if outcome == "worse":
            self.set_slots(w, max(rec.slots // 2, self.settings.start_slots))
        else:
            self.set_slots(w, min(rec.slots * 2, self.full))
        log.info("%s ramp step: p95 %.0f ms at %d slots (%s), now %d slots",
                 w.name, p95, row["slots"], outcome, rec.slots)
        rec.window = rec.gate_at = None  # a later check opens the next step
        if rec.slots >= self.full:
            self.finish(w, FULL)
        elif rec.decisions >= MAX_DECISIONS:
            rec.capped = True
            self.set_slots(w, self.largest_held(rec))
            log.warning("%s ramp stopped at %d slots after %d steps without reaching full",
                        w.name, rec.slots, MAX_DECISIONS)
            self.finish(w, CAPPED)

    def largest_held(self, rec: Record) -> int:
        """The most slots whose latest decision held; the start if none did."""
        held = [s for s, outcome in rec.latest.items() if outcome != "worse"]
        return max(held, default=self.settings.start_slots)

    def maybe_open(self, w: routing.Worker, now: float) -> None:
        """Open the next step once in-flight requests fit the slots, from a
        /metrics reading taken after that."""
        rec = self.records[w.name]
        if w.in_flight > rec.slots:
            rec.gate_at = None
            rec.note = f"waiting for in-flight requests to drop to {rec.slots}"
            return
        if rec.gate_at is None:
            rec.gate_at = now
        if w.state is None or w.state.measured_at < rec.gate_at:
            rec.note = "waiting for a fresh /metrics reading"
            return
        rec.window, rec.window_at, rec.note = w.ttft, now, None
        w.peak_in_flight = w.in_flight

    def note_step(self, rec: Record, row: dict, outcome: str) -> None:
        rec.steps = (rec.steps + [{**row, "outcome": outcome}])[-HISTORY:]
        rec.note = None

    def set_slots(self, w: routing.Worker, slots: int | None) -> None:
        self.records[w.name].slots = w.slots = slots

    def finish(self, w: routing.Worker, state: str) -> None:
        """The ramp is over: FULL (the line's limit) or CAPPED (stays at its slots)."""
        rec = self.records[w.name]
        rec.state, rec.window, rec.gate_at, rec.note = state, None, None, None
        if state == FULL:
            self.set_slots(w, None)

    async def run(self) -> None:
        while True:
            try:
                self.check()
            except Exception:
                log.exception("ramp check failed")
            await asyncio.sleep(CHECK_S)

    def stats(self) -> dict:
        return {"enabled": self.settings.enabled, "full_slots": self.full,
                "workers": {name: rec.view() for name, rec in self.records.items()}}
