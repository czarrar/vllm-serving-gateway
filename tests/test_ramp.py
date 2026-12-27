"""Ramp: a returning worker starts with a few slots and doubles them while
its time to first token holds. Histograms and clocks are scripted."""

import math

import httpx
import pytest

from cluster import mock_worker
from control import gateway, ramp, routing, scheduler
from control.admission import TenantBudget, WorkerState
from control.routing import Histogram
from test_gateway import FRESH, call_gateway

NOW = 1_000.0
STEP = ramp.STEP_S
BOUNDS = [*mock_worker.TTFT_BUCKETS, math.inf]


def empty() -> Histogram:
    return Histogram({le: 0.0 for le in BOUNDS}, 0.0)


def feed(w: routing.Worker, seconds: float, n: int = ramp.MIN_SAMPLES) -> None:
    """n more first tokens of `seconds` each, as the next /metrics reading shows them."""
    h = w.ttft or empty()
    w.ttft = Histogram({le: c + (n if seconds <= le else 0) for le, c in h.buckets.items()},
                       (h.sum or 0.0) + n * seconds)


def worker(name="w0") -> routing.Worker:
    w = routing.Worker(name, f"http://{name}", WorkerState(100_000, NOW))
    w.ttft = empty()
    return w


def look(r: ramp.Ramp, now: float, *workers, busy=True) -> None:
    """A /metrics reading at `now`, then a ramp check and the one right after
    it (which opens the next step after a decision). busy: every slot was in
    use at some point since the last step."""
    for w in workers:
        if w.state is not None:
            w.state.measured_at = now
        if busy:
            w.peak_in_flight = max(w.peak_in_flight, w.slots or r.full)
    r.check(now)
    r.check(now)


def ramped(full=16, start=None, *workers):
    """A ramp on fresh workers, checked once at NOW: ramping, first step open."""
    workers = workers or (worker(),)
    r = ramp.Ramp(ramp.Settings() if start is None else ramp.Settings(start_slots=start), list(workers), full=full)
    look(r, NOW, *workers)
    return r, workers[0]


def steps(r: ramp.Ramp, name="w0") -> list[str]:
    return [s["outcome"] for s in r.records[name].steps]


# --- reading the histogram ---

def test_quantile_interpolates_inside_its_bucket():
    h = {le: (50 if le >= 0.06 else 0) + (50 if le >= 0.25 else 0) for le in BOUNDS}
    # 50 samples at 50 ms (0.06 bucket), 50 at 200 ms (0.25 bucket).
    # rank 95 is 45 of the 50 in (0.1, 0.25]: 100 + 150 * 45/50
    assert ramp.quantile_ms(0.95, h) == pytest.approx(235.0)
    assert ramp.quantile_ms(0.5, h) == pytest.approx(60.0)  # exactly the top of the 0.06 bucket


def test_quantile_past_the_last_bucket_and_empty():
    h = {le: (5.0 if math.isinf(le) else 0.0) for le in BOUNDS}
    assert ramp.quantile_ms(0.95, h) == 2_560_000.0  # the largest finite bound, as Prometheus does
    assert ramp.quantile_ms(0.95, empty().buckets) is None


def test_mean_from_the_sum():
    w = worker()
    feed(w, 0.1, 10)
    feed(w, 0.3, 10)
    assert ramp.mean_ms(w.ttft) == pytest.approx(200.0)
    assert ramp.mean_ms(Histogram({math.inf: 3.0})) is None   # no _sum exported
    assert ramp.mean_ms(empty()) is None


def test_holds_rule():
    assert ramp.holds(100.0, 150.0)       # 1.5x
    assert not ramp.holds(100.0, 151.0)
    assert ramp.holds(20.0, 70.0)         # 3.5x but only 50 ms more
    assert not ramp.holds(20.0, 71.0)


def test_since_spots_a_restart():
    before = Histogram({0.1: 5.0, math.inf: 8.0}, 1.0)
    assert ramp.since(before, Histogram({0.1: 7.0, math.inf: 12.0}, 1.5)) == Histogram({0.1: 2.0, math.inf: 4.0}, 0.5)
    assert ramp.since(before, Histogram({0.1: 1.0, math.inf: 1.0})) is None        # counts went down
    assert ramp.since(before, Histogram({0.5: 9.0, math.inf: 9.0}, 2.0)) is None   # different buckets
    assert ramp.since(before, Histogram({0.1: 5.0, math.inf: 8.0}, 0.5)) is None   # sum went down
    assert ramp.since(before, Histogram({0.1: 5.0, math.inf: 8.0})).sum is None    # no sum: no mean


def test_parse_histogram_adds_engines_and_needs_inf():
    text = (
        '# TYPE vllm:time_to_first_token_seconds histogram\n'
        'vllm:time_to_first_token_seconds_bucket{engine="0",le="0.1",model_name="m"} 3\n'
        'vllm:time_to_first_token_seconds_bucket{engine="0",le="+Inf",model_name="m"} 4\n'
        'vllm:time_to_first_token_seconds_bucket{engine="1",le="0.1",model_name="m"} 1\n'
        'vllm:time_to_first_token_seconds_bucket{engine="1",le="+Inf",model_name="m"} 2\n'
        'vllm:time_to_first_token_seconds_bucket{engine="1",handle="x",le="0.1",model_name="m"} 0\n'
        'vllm:time_to_first_token_seconds_count{engine="0",model_name="m"} 4\n'
        'vllm:time_to_first_token_seconds_sum{engine="0",model_name="m"} 0.5\n'
        'vllm:time_to_first_token_seconds_sum{engine="1",model_name="m"} 0.25\n'
    )
    assert routing.parse_histogram(text) == Histogram({0.1: 4.0, math.inf: 6.0}, 0.75)
    assert routing.parse_histogram("vllm:num_requests_running 0\n") is None
    assert routing.parse_histogram('vllm:time_to_first_token_seconds_bucket{le="0.1"} 3\n') is None  # no +Inf
    bad_label = 'vllm:time_to_first_token_seconds_bucket{handle="0.1",le="+Inf"} 3\n'
    assert routing.parse_histogram(bad_label) == Histogram({math.inf: 3.0})  # le, not handle


@pytest.mark.anyio
async def test_scrape_reads_the_mock_workers_histogram(monkeypatch):
    monkeypatch.setattr(mock_worker, "ttft_counts", [0] * (len(mock_worker.TTFT_BUCKETS) + 1))
    monkeypatch.setattr(mock_worker, "ttft_sum", 0.0)
    mock_worker.observe(0.03)
    w = routing.Worker("w0", "http://w0")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_worker.app)) as client:
        await routing.scrape(client, w, 100_000)
    assert w.state is not None
    assert (w.ttft.buckets[0.02], w.ttft.buckets[0.04], w.ttft.count) == (0, 1, 1)
    assert w.ttft.sum == pytest.approx(0.03)

    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(500))) as client:
        await routing.scrape(client, w, 100_000)
    assert w.state is None and w.ttft is None


# --- the ramp ---

def test_starts_small_and_doubles_while_it_holds():
    r, w = ramped()
    assert w.slots == 4 and r.records["w0"].state == ramp.RAMPING
    feed(w, 0.05)
    look(r, NOW + STEP, w)               # baseline at 4 slots, then 8
    assert w.slots == 8
    feed(w, 0.07)                        # a bit slower, within 1.5x
    look(r, NOW + 2 * STEP, w)           # holds: 16 is the full limit, so done
    rec = r.stats()["workers"]["w0"]
    assert w.slots is None and rec["state"] == ramp.FULL and rec["capped"] is False
    assert steps(r) == ["baseline", "holds"]
    assert [s["slots"] for s in rec["steps"]] == [4, 8]
    assert rec["baseline_p95_ms"] == pytest.approx(59.0) and rec["baseline_mean_ms"] == pytest.approx(50.0)
    feed(w, 5.0)                         # once full, slowness alone changes nothing
    look(r, NOW + 3 * STEP, w)
    assert w.slots is None and len(r.records["w0"].steps) == 2


def test_halves_when_worse_but_not_below_the_start():
    r, w = ramped(full=32)
    feed(w, 0.05)
    look(r, NOW + STEP, w)
    feed(w, 0.06)
    look(r, NOW + 2 * STEP, w)
    assert w.slots == 16
    for i, want in ((3, 8), (4, 4), (5, 4)):
        feed(w, 0.5)                     # 10x the baseline
        look(r, NOW + i * STEP, w)
        assert w.slots == want           # the start is the floor
    assert steps(r) == ["baseline", "holds", "worse", "worse", "worse"]


def test_a_bucket_edge_alone_is_not_worse():
    """95 ms to 105 ms: p95 jumps from the 0.1 bucket into the 0.25 one,
    but the exact mean says it barely moved."""
    r, w = ramped()
    feed(w, 0.095)
    look(r, NOW + STEP, w)
    feed(w, 0.105)
    look(r, NOW + 2 * STEP, w)
    s = r.records["w0"].steps
    assert s[1]["p95_ms"] > 1.5 * s[0]["p95_ms"] + 50     # p95 alone would say worse
    assert steps(r) == ["baseline", "holds"] and w.slots is None


def test_waits_for_a_full_step_and_enough_first_tokens():
    r, w = ramped()
    feed(w, 0.05)
    look(r, NOW + STEP - 1, w)           # step not over yet
    assert w.slots == 4 and steps(r) == []
    r2, w2 = ramped()
    feed(w2, 0.05, ramp.MIN_SAMPLES - 1)
    look(r2, NOW + STEP, w2)
    assert w2.slots == 4 and r2.records["w0"].note == "waiting for 20 first tokens (19 so far)"
    feed(w2, 0.05, 1)                    # the step stays open until there are enough
    look(r2, NOW + STEP + 1, w2)
    assert w2.slots == 8 and steps(r2) == ["baseline"]


def test_unused_slots_decide_nothing():
    r, w = ramped()
    w.peak_in_flight = 3                 # never more than 3 of its 4 slots in use
    feed(w, 0.05)
    look(r, NOW + STEP, w, busy=False)
    assert w.slots == 4 and steps(r) == ["unused"] and r.records["w0"].decisions == 0
    assert r.records["w0"].baseline_ms is None


def test_capped_stops_at_the_largest_slots_that_held():
    r, w = ramped()
    feed(w, 0.05)
    look(r, NOW + STEP, w)               # baseline at 4: 8 slots
    t = NOW + STEP
    for _ in range(ramp.MAX_DECISIONS - 1):
        feed(w, 0.5)                     # always worse: 4, stays 4, ...
        t += STEP
        look(r, t, w)
    rec = r.stats()["workers"]["w0"]
    assert rec["state"] == ramp.CAPPED and rec["capped"] is True and w.slots == 4
    assert len(rec["steps"]) == ramp.MAX_DECISIONS
    feed(w, 0.05)
    look(r, t + STEP, w)
    assert w.slots == 4                  # no more steps until it comes back


def test_capped_at_the_most_slots_whose_latest_step_held():
    """8 keeps holding and 16 keeps failing. The 8th decision (8 held) moves
    it to 16; the cap brings it back to 8, not the full 32 or the failing 16."""
    r, w = ramped(full=32)
    feed(w, 0.05)
    look(r, NOW + STEP, w)               # 4 (baseline): 8
    t = NOW + STEP
    for i in range(ramp.MAX_DECISIONS - 1):
        feed(w, 0.06 if i % 2 == 0 else 0.5)   # 8 holds, 16 worse, 8 holds, ...
        t += STEP
        look(r, t, w)
    assert steps(r)[-2:] == ["worse", "holds"]
    assert r.records["w0"].state == ramp.CAPPED and w.slots == 8


def test_capped_after_a_slot_count_failed_later_does_not_use_it():
    """8 held once, then failed: the cap does not trust it."""
    r, w = ramped(full=32)
    feed(w, 0.05)
    look(r, NOW + STEP, w)               # 4 (baseline): 8
    feed(w, 0.06)
    look(r, NOW + 2 * STEP, w)           # 8 holds: 16
    t = NOW + 2 * STEP
    for _ in range(ramp.MAX_DECISIONS - 2):
        feed(w, 0.5)                     # 16 worse, 8 worse, 4 worse, ...
        t += STEP
        look(r, t, w)
    assert r.records["w0"].state == ramp.CAPPED and w.slots == 4


def test_no_histogram_gets_full_slots_after_three_steps_flagged():
    r, w = ramped()
    w.ttft = None
    look(r, NOW + 1, w)
    look(r, NOW + 1 + 2 * STEP, w)
    assert w.slots == 4 and "no time-to-first-token histogram" in r.records["w0"].note
    look(r, NOW + 1 + ramp.NO_HISTOGRAM_STEPS * STEP, w)
    rec = r.stats()["workers"]["w0"]
    assert w.slots is None and rec["state"] == ramp.FULL and rec["capped"] is True
    assert "unmeasured" in rec["note"]


def test_each_worker_ramps_on_its_own():
    a, b = worker("w0"), worker("w1")
    r = ramp.Ramp(ramp.Settings(), [a, b], full=16)
    look(r, NOW, a, b)
    feed(a, 0.05)
    look(r, NOW + STEP, a, b)            # b had no first tokens
    assert (a.slots, b.slots) == (8, 4)


# --- when a step opens ---

def test_after_halving_the_next_step_waits_for_in_flight_to_drop():
    r, w = ramped()
    feed(w, 0.05)
    look(r, NOW + STEP, w)               # baseline: 8 slots
    feed(w, 0.5)
    w.in_flight = 8
    t = NOW + 2 * STEP
    look(r, t, w)                        # worse: 4 slots, but 8 still in flight
    assert w.slots == 4 and r.records["w0"].window is None
    assert "drop to 4" in r.records["w0"].note
    w.in_flight = 4
    feed(w, 0.5)                         # first tokens of the old requests: not in the next step
    look(r, t + 2, w)
    assert r.records["w0"].window == w.ttft and r.records["w0"].window_at == t + 2


def test_the_first_step_waits_too_when_it_returns_busy():
    w = worker()
    w.in_flight = 10                     # back with requests from before it left
    r = ramp.Ramp(ramp.Settings(), [w], full=16)
    look(r, NOW, w)
    assert r.records["w0"].window is None and "drop to 4" in r.records["w0"].note
    w.in_flight = 2
    look(r, NOW + 1, w)
    assert r.records["w0"].window is not None


def test_a_step_opens_only_from_a_reading_after_the_gate():
    r = ramp.Ramp(ramp.Settings(), [w := worker()], full=16)
    w.state.measured_at = NOW - 0.5      # the last reading is older than this check
    r.check(NOW)                         # starts the ramp
    r.check(NOW)                         # in-flight fits: the gate passes, but the reading is old
    assert r.records["w0"].window is None and "fresh /metrics" in r.records["w0"].note
    w.state.measured_at = NOW + 0.5
    r.check(NOW + 1)
    assert r.records["w0"].window is not None


# --- coming back ---

def test_a_cold_worker_is_limited_before_it_is_ready():
    w = worker()
    w.warm = False
    r = ramp.Ramp(ramp.Settings(), [w], full=16)
    look(r, NOW, w)
    assert w.slots == 4 and r.records["w0"].state == ramp.WAITING
    w.warm = True
    look(r, NOW + 1, w)
    assert w.slots == 4 and r.records["w0"].state == ramp.RAMPING


@pytest.mark.anyio
async def test_a_worker_warmed_between_ramp_checks_is_not_slammed():
    """Warmup marks a worker warm and the line sends at once, before the ramp
    looks again: the worker must already be at its starting slots."""
    w = worker()
    w.warm = False
    r = ramp.Ramp(ramp.Settings(), [w], full=16)
    look(r, NOW, w)
    s = scheduler.Scheduler([w], TenantBudget(1_000_000), max_in_flight=16)
    tickets = []
    for _ in range(10):
        s.budget.spend("t", 200, NOW)
        tickets.append(s.submit(tenant="t", priority=scheduler.BATCH, prompt_tokens=100, max_tokens=100, now=NOW))
    w.warm = True                        # warmup done; no ramp check yet
    s.dispatch(NOW)
    assert w.in_flight == 4
    for t in tickets:
        t.result.cancel()


def test_away_over_5_s_ramps_again_but_a_blip_does_not():
    r, w = ramped(full=8)
    feed(w, 0.05)
    look(r, NOW + STEP, w)
    assert w.slots is None               # 4 -> 8 = full
    saved = w.state
    w.state = None                       # one failed /metrics read
    look(r, NOW + STEP + 1, w)
    w.state = saved
    look(r, NOW + STEP + 3, w)           # back 2 s later: same ramp
    assert w.slots is None and r.records["w0"].times_ramped == 1
    w.state = None                       # gone for a while: a restart
    look(r, NOW + STEP + 4, w)
    look(r, NOW + STEP + 4 + ramp.RESTART_GAP_S + 1, w)
    assert w.slots == 4 and r.records["w0"].state == ramp.WAITING  # cut while still away
    w.state = saved
    look(r, NOW + STEP + 4 + ramp.RESTART_GAP_S + 2, w)
    assert w.slots == 4 and r.records["w0"].times_ramped == 2


def test_seen_leaving_then_back_after_a_long_gap_ramps_again():
    """The ramp saw it leave, but no check ran again until after the 5 s
    (say the event loop stalled), so the slots weren't cut while away."""
    r, w = ramped(full=8)
    feed(w, 0.05)
    look(r, NOW + STEP, w)
    saved, w.state = w.state, None
    look(r, NOW + STEP + 1, w)
    w.state = saved
    look(r, NOW + STEP + 1 + ramp.RESTART_GAP_S + 1, w)
    assert w.slots == 4 and r.records["w0"].times_ramped == 2


def test_a_quick_restart_shows_in_the_histogram():
    """vLLM restarted between two readings: never away, but its counts went back to 0."""
    r, w = ramped(full=8)
    feed(w, 0.05)
    look(r, NOW + STEP, w)
    assert w.slots is None
    w.ttft = empty()
    look(r, NOW + STEP + 1, w)
    assert w.slots == 4 and r.records["w0"].times_ramped == 2


def test_a_restart_in_the_middle_of_a_step_starts_over():
    r, w = ramped(full=32)
    feed(w, 0.05)
    look(r, NOW + STEP, w)               # 8 slots, next step open
    feed(w, 0.05, 5)
    w.ttft = empty()                     # counts back at 0
    look(r, NOW + STEP + 1, w)
    rec = r.records["w0"]
    assert w.slots == 4 and rec.times_ramped == 2 and rec.steps == [] and rec.baseline_ms is None


def test_a_capped_worker_ramps_again_when_it_returns():
    r, w = ramped()
    rec = r.records["w0"]
    rec.state, rec.capped = ramp.CAPPED, True
    w.state, saved = None, w.state
    look(r, NOW + 1, w)
    look(r, NOW + 1 + ramp.RESTART_GAP_S + 1, w)
    w.state = saved
    look(r, NOW + 1 + ramp.RESTART_GAP_S + 2, w)
    assert rec.state == ramp.RAMPING and rec.capped is False and w.slots == 4


# --- settings, the line, the gateway ---

def test_off_means_full_slots():
    w = worker()
    w.slots = 4
    r = ramp.Ramp(ramp.Settings(enabled=False), [w], full=16)
    look(r, NOW, w)
    assert w.slots is None and r.stats()["workers"]["w0"]["state"] == ramp.OFF


def test_start_at_or_above_full_is_full_at_once():
    r, w = ramped(full=16, start=16)
    assert w.slots is None and r.records["w0"].state == ramp.FULL


def test_settings_from_env():
    assert ramp.Settings.from_env({}) == ramp.Settings(True, 4, 10.0)
    assert ramp.Settings.from_env({"RAMP": " Off "}).enabled is False
    assert ramp.Settings.from_env({"RAMP_START_SLOTS": "2", "RAMP_STEP_S": "1.5"}) == ramp.Settings(True, 2, 1.5)
    for bad in ({"RAMP_START_SLOTS": "0"}, {"RAMP_STEP_S": "-1"}, {"RAMP_STEP_S": "nan"}, {"RAMP_STEP_S": "inf"}):
        with pytest.raises(ValueError):
            ramp.Settings.from_env(bad)


@pytest.mark.anyio
async def test_the_line_sends_only_as_many_as_the_ramp_allows():
    w = worker()
    w.slots = 2
    s = scheduler.Scheduler([w], TenantBudget(1_000_000), max_in_flight=16)
    tickets = []
    for _ in range(5):
        s.budget.spend("t", 200, NOW)
        tickets.append(s.submit(tenant="t", priority=scheduler.BATCH, prompt_tokens=100, max_tokens=100, now=NOW))
    assert w.in_flight == 2 and w.peak_in_flight == 2 and len(s.waiting) == 3
    w.slots = None                       # ramp done: the full limit
    s.dispatch(NOW)
    assert w.in_flight == 5 and not s.waiting
    for t in tickets:
        t.result.cancel()


@pytest.mark.anyio
async def test_stats_show_the_ramp():
    async with call_gateway(httpx.MockTransport(lambda req: httpx.Response(200, json={})), states=(FRESH,)) as gw:
        off = (await gw.get("/stats")).json()["ramp"]
        state = gateway.app.state
        state.ramp = ramp.Ramp(ramp.Settings(), state.workers, full=16)
        on = (await gw.get("/stats")).json()["ramp"]
    assert off["enabled"] is False and off["workers"]["worker-0"]["state"] == ramp.OFF
    assert on["enabled"] is True and on["full_slots"] == 16
    assert on["workers"]["worker-0"]["state"] == ramp.WAITING and on["workers"]["worker-0"]["slots"] == 4
