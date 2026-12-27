"""Warmup: rounds until time to first token settles, cold workers get no
traffic, restarts make a worker cold again. Times are scripted, not slept."""

import asyncio

import httpx
import pytest

from cluster import mock_worker
from control import admission, gateway, routing, scheduler, warmup
from test_gateway import GOOD, call_gateway, idle, recorder
from test_overflow import Clock, fallback

ON = warmup.Settings(enabled=True, max_rounds=5)
PER_ROUND = sum(len(group) for group in warmup.practice(1))

def scripted(*slowest_by_round: float):
    """A measure() whose rounds have these slowest times (every other request is 1 ms).
    Records every practice request it got."""
    calls: list[tuple[str, dict]] = []

    async def measure(worker, payload):
        n = len(calls)
        calls.append((worker.name, payload))
        rnd = min(n // PER_ROUND, len(slowest_by_round) - 1)
        return slowest_by_round[rnd] if n % PER_ROUND == 0 else 1.0

    return measure, calls

def one_worker(state=None):
    return routing.Worker("worker-0", "http://w0", state if state is not None else idle())


def started(wu: warmup.Warmup, worker: routing.Worker) -> warmup.Warmup:
    """As check() does before warm(): the worker has just been seen fresh."""
    wu.records[worker.name].seen_at = wu.clock()
    return wu

def test_settled_rule():
    assert warmup.settled(100.0, 115.0)        # 15% slower
    assert warmup.settled(100.0, 81.0)         # 19% faster
    assert not warmup.settled(100.0, 75.0)     # still dropping
    assert not warmup.settled(100.0, 130.0)    # got worse
    assert warmup.settled(2.0, 6.0)            # tiny numbers: within 5 ms

@pytest.mark.parametrize("rounds, want_rounds", [
    ((500.0, 40.0, 38.0), 3),        # drops, then settles at round 3
    ((40.0, 42.0), 2),               # already steady: the minimum of 2 rounds
])
@pytest.mark.anyio
async def test_warm_once_settled(rounds, want_rounds):
    w = one_worker()
    measure, calls = scripted(*rounds)
    wu = started(warmup.Warmup(ON, [w], measure=measure), w)
    assert w.warm is False
    await wu.warm(w)
    rec = wu.stats()["workers"]["worker-0"]
    assert w.warm is True
    assert (rec["state"], rec["settled"], len(rec["slowest_ms_by_round"])) == ("warm", True, want_rounds)
    assert len(calls) == want_rounds * PER_ROUND

@pytest.mark.anyio
async def test_declared_warm_but_flagged_after_max_rounds():
    w = one_worker()
    measure, _ = scripted(800.0, 400.0, 200.0, 100.0, 50.0)  # halves every round
    wu = started(warmup.Warmup(warmup.Settings(max_rounds=4), [w], measure=measure), w)
    await wu.warm(w)
    rec = wu.stats()["workers"]["worker-0"]
    assert w.warm and rec["settled"] is False
    assert rec["slowest_ms_by_round"] == [800.0, 400.0, 200.0, 100.0]

@pytest.mark.anyio
async def test_failed_practice_request_keeps_worker_cold():
    w = one_worker()

    async def measure(worker, payload):
        raise warmup.WarmupError("status 500")

    clock = Clock()
    wu = warmup.Warmup(ON, [w], measure=measure, clock=clock)
    await wu.warm(w)
    rec = wu.records["worker-0"]
    assert not w.warm and rec.state == "cold" and "status 500" in rec.error
    assert rec.retry_at == clock.t + warmup.RETRY_S

def test_practice_set_shapes():
    groups = warmup.practice(1)
    sizes = [len(g) for g in groups]
    assert sizes == [1, 1, 1, warmup.AT_ONCE]
    longest = max(len(p["messages"][-1]["content"]) for g in groups for p in g)
    assert 4_000 < longest < 6_000  # a large prefill that leaves room for the answer
    assert any(p["messages"][0].get("content") == warmup.APP_SYSTEM_PROMPT for g in groups for p in g)
    assert all(p["model"] == "texttinyllama" and p["max_tokens"] == warmup.PRACTICE_MAX_TOKENS
               for g in groups for p in g)


def test_long_prompt_differs_each_round_and_attempt_but_system_prompt_does_not():
    def start(r, a):  # the first 16-token block is enough to stop any prefix reuse
        return warmup.practice(r, a)[1][0]["messages"][0]["content"][:40]
    assert len({start(1, 1), start(2, 1), start(1, 2)}) == 3
    assert warmup.practice(1, 1)[2] == warmup.practice(2, 3)[2]

@pytest.mark.anyio
async def test_check_starts_warming_only_with_fresh_numbers_and_after_retry():
    w = routing.Worker("worker-0", "http://w0")  # no numbers yet
    measure, calls = scripted(10.0, 10.0)
    clock = Clock()
    wu = warmup.Warmup(ON, [w], measure=measure, clock=clock)
    wu.check()
    assert wu.records["worker-0"].state == "cold" and not wu.tasks
    w.state = idle(measured_at=clock.t)
    wu.records["worker-0"].retry_at = clock.t + 1  # just failed
    wu.check()
    assert not wu.tasks
    clock.t += 1
    wu.check()
    assert wu.records["worker-0"].state == "warming"
    await wu.tasks["worker-0"]
    assert w.warm and len(calls) == 2 * PER_ROUND

@pytest.mark.anyio
async def test_quiet_worker_goes_cold_but_a_blip_does_not():
    clock = Clock()
    w = one_worker(idle(measured_at=clock.t))
    measure, _ = scripted(10.0, 10.0)
    wu = warmup.Warmup(ON, [w], measure=measure, clock=clock)
    wu.check()
    await wu.tasks["worker-0"]
    assert w.warm
    w.state = None             # one failed /metrics read
    clock.t += 3
    wu.check()
    assert w.warm              # 3 s quiet: still warm
    clock.t += ON.cold_after_s
    wu.check()
    assert not w.warm and wu.records["worker-0"].state == "cold"
    w.state = idle(measured_at=clock.t)   # back after a restart: warmed again
    wu.check()
    await wu.tasks["worker-0"]
    assert w.warm and wu.records["worker-0"].times_warmed == 2

def test_off_means_every_worker_warm():
    w = routing.Worker("worker-0", "http://w0")
    w.warm = False
    wu = warmup.Warmup(warmup.Settings(enabled=False), [w])
    wu.check()
    assert w.warm and wu.stats()["workers"]["worker-0"]["state"] == "warm" and not wu.tasks

def test_settings_from_env():
    assert warmup.Settings.from_env({}) == warmup.Settings()
    assert warmup.Settings.from_env({"WARMUP": "0"}).enabled is False
    s = warmup.Settings.from_env({"WARMUP_MAX_ROUNDS": "3", "WARMUP_TIMEOUT_S": "9", "WARMUP_COLD_AFTER_S": ""})
    assert (s.max_rounds, s.timeout_s, s.cold_after_s) == (3, 9.0, 10.0)
    for bad in ({"WARMUP_MAX_ROUNDS": "1"}, {"WARMUP_TIMEOUT_S": "0"}, {"WARMUP_COLD_AFTER_S": "2"}):
        with pytest.raises(ValueError):
            warmup.Settings.from_env(bad)

def test_ready_is_fresh_and_warm():
    now = 1000.0
    a, b, c = (routing.Worker(n, f"http://{n}", idle(measured_at=now)) for n in "abc")
    b.warm = False
    c.state = None
    assert routing.ready([a, b, c], now) == [a]
    assert routing.fresh([a, b, c], now) == [a, b]

CHUNK = 'data: {"choices": [{"index": 0, "delta": {"content": "hi"}}]}\n\n'


class SlowStream(httpx.AsyncByteStream):
    """A streamed answer: wait, first chunk, wait again, the rest."""

    def __init__(self, before_s, after_s, first=CHUNK):
        self.before_s, self.after_s, self.first = before_s, after_s, first

    async def __aiter__(self):
        await asyncio.sleep(self.before_s)
        yield self.first.encode()
        await asyncio.sleep(self.after_s)
        yield (CHUNK + "data: [DONE]\n\n").encode()


def streaming(before_s, after_s, first=CHUNK):
    return httpx.MockTransport(lambda req: httpx.Response(
        200, stream=SlowStream(before_s, after_s, first), headers={"content-type": "text/event-stream"}))


@pytest.mark.anyio
async def test_first_token_ms_stops_the_clock_at_the_first_chunk():
    w = routing.Worker("worker-0", "http://w0")
    async with httpx.AsyncClient(transport=streaming(0.05, 0.3)) as client:
        t0 = asyncio.get_running_loop().time()
        ms = await warmup.first_token_ms(client, w, warmup.practice(1)[0][0], timeout_s=5)
        total = (asyncio.get_running_loop().time() - t0) * 1000
    assert 50 <= ms < 200 and total >= 350  # first chunk timed, whole answer still read


@pytest.mark.anyio
async def test_first_token_ms_times_the_mock_workers_cold_start(monkeypatch):
    monkeypatch.setattr(mock_worker, "served", 0)
    monkeypatch.setattr(mock_worker, "COLD_REQUESTS", 1)
    monkeypatch.setattr(mock_worker, "COLD_S", 0.2)
    w = routing.Worker("worker-0", "http://w0")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_worker.app)) as client:
        cold = await warmup.first_token_ms(client, w, warmup.practice(1)[0][0], timeout_s=5)
        warm = await warmup.first_token_ms(client, w, warmup.practice(1)[0][0], timeout_s=5)
    assert cold >= 200 and warm < 100


@pytest.mark.anyio
async def test_first_token_ms_raises_on_error_status_empty_or_error_chunk():
    w = routing.Worker("worker-0", "http://w0")
    error_chunk = 'data: {"error": {"message": "engine died", "code": 500}}\n\n'
    transports = [
        httpx.MockTransport(lambda req: httpx.Response(500)),
        httpx.MockTransport(lambda req: httpx.Response(200, text="data: [DONE]\n\n")),
        streaming(0.0, 0.0, first=error_chunk),  # vLLM: an error after the stream began, status 200
    ]
    for transport in transports:
        async with httpx.AsyncClient(transport=transport) as client:
            with pytest.raises(warmup.WarmupError):
                await warmup.first_token_ms(client, w, warmup.practice(1)[0][0], timeout_s=5)


@pytest.mark.anyio
async def test_first_token_ms_timeout_covers_the_whole_request():
    """A worker that keeps sending bytes still can't take longer than timeout_s."""
    w = routing.Worker("worker-0", "http://w0")
    async with httpx.AsyncClient(transport=streaming(0.0, 1.0)) as client:
        with pytest.raises(TimeoutError):
            await warmup.first_token_ms(client, w, warmup.practice(1)[0][0], timeout_s=0.3)


@pytest.mark.anyio
async def test_one_failure_in_a_group_cancels_the_rest():
    w = one_worker()
    cancelled = []

    async def measure(worker, payload):
        text = payload["messages"][-1]["content"]
        if text.endswith("with A."):
            raise warmup.WarmupError("status 500")
        if "starts with" in text:  # the other three of the four-at-once group
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                cancelled.append(text)
                raise
        return 1.0

    wu = started(warmup.Warmup(ON, [w], measure=measure), w)
    await wu.warm(w)
    assert not w.warm and "status 500" in wu.records["worker-0"].error
    assert len(cancelled) == 3


@pytest.mark.anyio
async def test_quiet_while_warming_stays_cold():
    clock = Clock()
    w = one_worker(idle(measured_at=clock.t))

    async def measure(worker, payload):
        clock.t += 2  # each practice request "takes" 2 s, and /metrics has gone quiet
        return 1.0

    wu = warmup.Warmup(ON, [w], measure=measure, clock=clock)
    wu.check()
    await wu.tasks["worker-0"]
    rec = wu.records["worker-0"]
    assert not w.warm and rec.state == "cold" and rec.times_warmed == 0


@pytest.mark.anyio
async def test_stop_cancels_warming():
    w = one_worker()

    async def measure(worker, payload):
        await asyncio.sleep(10)

    wu = warmup.Warmup(ON, [w], measure=measure)
    wu.check()
    await asyncio.sleep(0)
    await wu.stop()
    assert wu.tasks["worker-0"].cancelled() and not w.warm


@pytest.mark.anyio
async def test_cold_worker_gets_no_user_traffic():
    calls = []
    async with call_gateway(recorder(calls), warm=ON) as gw:
        gateway.app.state.workers[1].warm = True   # worker-1 warmed, worker-0 still cold
        for _ in range(3):
            r = await gw.post("/v1/chat/completions", json=GOOD)
            assert r.status_code == 200 and r.headers["X-Worker"] == "worker-1"
    assert calls == ["w1"] * 3

@pytest.mark.anyio
async def test_no_warm_worker_is_503_warming_up():
    calls = []
    async with call_gateway(recorder(calls), warm=ON) as gw:
        r = await gw.post("/v1/chat/completions", json=GOOD)
        stats = (await gw.get("/stats")).json()
    assert r.status_code == 503 and r.json()["error"]["type"] == "warming_up"
    assert r.headers["Retry-After"] == "5"
    assert calls == []
    assert stats["warmup"]["workers"]["worker-0"]["state"] == "cold"

@pytest.mark.anyio
async def test_warming_up_goes_to_the_fallback():
    sent = []
    async with call_gateway(recorder([]), warm=ON, fallback=fallback(calls=sent)) as gw:
        r = await gw.post("/v1/chat/completions", json=GOOD)
    assert r.status_code == 200
    assert r.headers["X-Via"] == "overflow" and r.headers["X-Overflow-Reason"] == "warming_up"
    assert len(sent) == 1

@pytest.mark.anyio
async def test_line_drops_with_warming_up_when_workers_go_cold():
    """A request already in line when every worker turns cold is dropped
    at its deadline as warming_up, not no_signal."""
    workers = [routing.Worker("worker-0", "http://w0", idle())]
    workers[0].warm = False
    sched = scheduler.Scheduler(workers, admission.TenantBudget(), budget_s={"batch": 0.0, "interactive": 0.0})
    t = sched.submit(tenant="t", priority="batch", prompt_tokens=10, max_tokens=10, now=0.0)
    sched.dispatch(now=workers[0].state.measured_at)
    assert t.result.result().reason == "warming_up"
