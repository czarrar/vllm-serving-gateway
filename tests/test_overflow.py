"""Overflow to the fallback model: which refusals leave, the spend limits, and
the early leave for interactive requests. The fallback is a mock transport."""

import asyncio
import json
import time
from pathlib import Path

import anyio
import httpx
import pytest

from cluster import mock_overflow
from control import admission, gateway, overflow, scheduler
from test_gateway import FRESH, GOOD, call_gateway, idle, recorder, wait_until

ON = overflow.Settings(base_url="http://fallback/v1", api_key="k", model="qwen-fallback")
STALE = (None, None)  # no worker numbers: admission says 503 no_signal


class Clock:
    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def fallback(settings=ON, answer=None, calls=None, clock=time.time) -> overflow.Overflow:
    """An Overflow whose backend is a mock: answers 200 (or `answer(req)`), and
    records each request it got in `calls`."""
    def handle(req):
        if calls is not None:
            calls.append(req)
        return answer(req) if answer else httpx.Response(200, json={"model": "qwen-fallback", "choices": []})

    return overflow.Overflow(settings, httpx.AsyncClient(transport=httpx.MockTransport(handle)), clock=clock)


def blocked_worker():
    """A worker whose one slot is taken until `gate` is set."""
    gate = asyncio.Event()

    async def worker(req):
        await gate.wait()
        return httpx.Response(200, json={})

    return httpx.MockTransport(worker), gate


@pytest.mark.anyio
async def test_no_signal_goes_to_fallback_with_its_model_and_capped_tokens():
    calls = []
    async with call_gateway(recorder([]), states=STALE, fallback=fallback(calls=calls)) as gw:
        r = await gw.post("/v1/chat/completions",
                          json={**GOOD, "temperature": 0.2, "max_completion_tokens": 900})
    assert r.status_code == 200
    assert r.headers["X-Via"] == "overflow"
    assert r.headers["X-Overflow-Reason"] == "no_signal"
    assert "X-Worker" not in r.headers
    body = json.loads(calls[0].content)
    assert body["model"] == "qwen-fallback"
    assert body["max_tokens"] == 64  # guard caps 900 to 512, overflow clamps to 64
    assert body["temperature"] == 0.2  # other fields pass through
    assert body["n"] == 1 and "max_completion_tokens" not in body
    assert calls[0].url == "http://fallback/v1/chat/completions"
    assert calls[0].headers["Authorization"] == "Bearer k"
    assert gateway.app.state.overflow.stats()["by_reason"] == {"no_signal": 1}


@pytest.mark.anyio
async def test_send_keeps_its_own_cap_even_without_the_guard():
    # The guard already refuses n > 1 and removes max_completion_tokens; overflow
    # does not rely on that.
    calls = []
    ov = fallback(calls=calls)
    payload = dict(GOOD, max_tokens=512, n=4, max_completion_tokens=900, best_of=4)
    assert (await ov.send(payload, "queue_full")).note == "ok"
    body = json.loads(calls[0].content)
    assert body["max_tokens"] == 64 and body["n"] == 1
    assert "max_completion_tokens" not in body and "best_of" not in body


@pytest.mark.anyio
async def test_local_answers_are_marked_local():
    async with call_gateway(recorder([]), fallback=fallback()) as gw:
        ok = await gw.post("/v1/chat/completions", json=GOOD)
        bad = await gw.post("/v1/chat/completions", json={**GOOD, "model": "gpt-5"})
    assert ok.headers["X-Via"] == "local" and ok.headers["X-Worker"] == "worker-0"
    assert bad.headers["X-Via"] == "local" and bad.status_code == 400
    assert gateway.app.state.overflow.sent == 0


@pytest.mark.anyio
async def test_429_never_overflows():
    calls = []
    async with call_gateway(recorder([]), tokens_per_min=600, fallback=fallback(calls=calls)) as gw:
        await gw.post("/v1/chat/completions", json=GOOD)
        r = await gw.post("/v1/chat/completions", json=GOOD)
    assert (r.status_code, r.json()["error"]["type"]) == (429, "tenant_tokens")
    assert r.headers["X-Via"] == "local"
    assert "X-Overflow" not in r.headers
    assert calls == []


@pytest.mark.parametrize(
    "error, leaves",
    [(httpx.ConnectError, True), (httpx.ReadTimeout, False), (httpx.RemoteProtocolError, False)],
)
@pytest.mark.anyio
async def test_only_a_worker_we_never_reached_overflows(error, leaves):
    def fail(req):
        raise error("worker failed", request=req)

    calls = []
    async with call_gateway(httpx.MockTransport(fail), states=(FRESH,), fallback=fallback(calls=calls)) as gw:
        r = await gw.post("/v1/chat/completions", json=GOOD)
    assert (r.headers["X-Via"] == "overflow") is leaves
    assert len(calls) == int(leaves)
    assert gateway.app.state.workers[0].in_flight == 0


@pytest.mark.anyio
async def test_full_line_overflows():
    transport, gate = blocked_worker()
    async with call_gateway(transport, states=(FRESH,), max_in_flight=1, fallback=fallback()) as gw:
        line = gateway.app.state.scheduler
        line.max_queue = 1
        held = [asyncio.create_task(gw.post("/v1/chat/completions", json=GOOD)) for _ in range(2)]
        await wait_until(lambda: len(line.waiting) == 1)
        r = await gw.post("/v1/chat/completions", json=GOOD)
        gate.set()
        await asyncio.gather(*held)
    assert (r.status_code, r.headers["X-Overflow-Reason"]) == (200, "queue_full")


@pytest.mark.anyio
async def test_off_returns_local_refusal_marked_off():
    async with call_gateway(recorder([]), states=STALE) as gw:  # default: no base URL
        r = await gw.post("/v1/chat/completions", json=GOOD)
    assert (r.status_code, r.json()["error"]["type"]) == (503, "no_signal")
    assert r.headers["X-Via"] == "local"
    assert r.headers["X-Overflow"] == "off"
    assert r.headers["Retry-After"] == "1"


@pytest.mark.anyio
async def test_total_cap():
    settings = overflow.Settings(**{**ON.__dict__, "max_requests": 2})
    async with call_gateway(recorder([]), states=STALE, fallback=fallback(settings)) as gw:
        answers = [await gw.post("/v1/chat/completions", json=GOOD) for _ in range(3)]
    assert [a.status_code for a in answers] == [200, 200, 503]
    assert answers[2].headers["X-Overflow"] == "total_cap"
    stats = gateway.app.state.overflow.stats()
    assert (stats["sent"], stats["total_left"], stats["skipped"]) == (2, 0, {"total_cap": 1})


@pytest.mark.anyio
async def test_minute_cap_resets_after_a_minute():
    clock = Clock()
    settings = overflow.Settings(**{**ON.__dict__, "per_minute": 1})
    ov = fallback(settings, clock=clock)
    assert (await ov.send(dict(GOOD, max_tokens=8), "no_signal")).note == "ok"
    assert (await ov.send(dict(GOOD, max_tokens=8), "no_signal")).note == "minute_cap"
    clock.t += overflow.WINDOW_S
    assert (await ov.send(dict(GOOD, max_tokens=8), "no_signal")).note == "ok"


@pytest.mark.anyio
async def test_failures_in_a_row_pause_it():
    clock, status = Clock(), [500]
    settings = overflow.Settings(**{**ON.__dict__, "errors_to_pause": 2, "pause_s": 30})
    ov = fallback(settings, answer=lambda req: httpx.Response(status[0], json={}), clock=clock)
    payload = dict(GOOD, max_tokens=8)
    assert [(await ov.send(payload, "queue_full")).note for _ in range(2)] == ["error", "error"]
    assert (await ov.send(payload, "queue_full")).note == "paused"
    clock.t += 30
    status[0] = 200
    assert (await ov.send(payload, "queue_full")).note == "ok"
    assert ov.errors_in_row == 0
    assert (ov.errors, ov.ok, dict(ov.skipped)) == (2, 1, {"paused": 1})


@pytest.mark.parametrize(
    "answer",
    [
        lambda req: httpx.Response(502, json={}),
        lambda req: httpx.Response(200, content=b"not json"),
        lambda req: (_ for _ in ()).throw(httpx.ConnectError("down", request=req)),
    ],
)
@pytest.mark.anyio
async def test_fallback_failure_returns_the_local_refusal(answer):
    async with call_gateway(recorder([]), states=STALE, fallback=fallback(answer=answer)) as gw:
        r = await gw.post("/v1/chat/completions", json=GOOD)
    assert (r.status_code, r.json()["error"]["type"]) == (503, "no_signal")
    assert (r.headers["X-Via"], r.headers["X-Overflow"]) == ("local", "error")


@pytest.mark.anyio
async def test_interactive_leaves_the_line_after_patience_and_is_refunded():
    settings = overflow.Settings(**{**ON.__dict__, "patience_s": 0.1})
    transport, gate = blocked_worker()
    async with call_gateway(transport, states=(FRESH,), max_in_flight=1, fallback=fallback(settings)) as gw:
        state = gateway.app.state
        first = asyncio.create_task(gw.post("/v1/chat/completions", json=GOOD))
        await wait_until(lambda: state.workers[0].in_flight == 1)
        before = state.budget.left("chat", time.time())
        r = await gw.post("/v1/chat/completions", json=GOOD, headers={"X-Tenant": "chat"})
        assert (r.status_code, r.headers["X-Overflow-Reason"]) == (200, "queue_wait")
        assert state.scheduler.waiting == []
        assert state.budget.left("chat", time.time()) >= before  # charged, then refunded
        assert state.workers[0].in_flight == 1  # only the first request's slot
        gate.set()
        await first


@pytest.mark.anyio
async def test_batch_does_not_leave_early(monkeypatch):
    """Batch waits for the normal drop (here, its deadline passing), then overflows."""
    monkeypatch.setattr(scheduler, "DISCONNECT_CHECK_S", 0.02)
    monkeypatch.setattr(scheduler, "OVERDUE_S", 0.0)
    settings = overflow.Settings(**{**ON.__dict__, "patience_s": 0.05})
    transport, gate = blocked_worker()
    async with call_gateway(transport, states=(FRESH,), max_in_flight=1, fallback=fallback(settings)) as gw:
        state = gateway.app.state
        state.scheduler.budget_s[scheduler.BATCH] = 0.3
        first = asyncio.create_task(gw.post("/v1/chat/completions", json=GOOD, headers={"X-Tenant": "chat"}))
        await wait_until(lambda: state.workers[0].in_flight == 1)
        start = time.time()
        small = {**GOOD, "max_tokens": 8}  # estimate ~0.07 s, so it fits the 0.3 s budget at first
        r = await gw.post("/v1/chat/completions", json=small, headers={"X-Tenant": "evals"})
        assert time.time() - start >= 0.2  # far past the 0.05 s patience
        assert r.headers["X-Overflow-Reason"] == "queue_timeout"
        gate.set()
        await first


@pytest.mark.parametrize("block", ["total_cap", "paused"])
@pytest.mark.anyio
async def test_interactive_stays_in_line_when_overflow_cant_take_it(block, monkeypatch):
    monkeypatch.setattr(scheduler, "DISCONNECT_CHECK_S", 0.02)
    settings = overflow.Settings(**{**ON.__dict__, "patience_s": 0.05})
    ov = fallback(settings)
    if block == "total_cap":
        ov.sent = settings.max_requests
    else:
        ov.paused_until = time.time() + 60
    transport, gate = blocked_worker()
    async with call_gateway(transport, states=(FRESH,), max_in_flight=1, fallback=ov) as gw:
        state = gateway.app.state
        first = asyncio.create_task(gw.post("/v1/chat/completions", json=GOOD))
        await wait_until(lambda: state.workers[0].in_flight == 1)
        chat = asyncio.create_task(gw.post("/v1/chat/completions", json=GOOD, headers={"X-Tenant": "chat"}))
        await asyncio.sleep(0.2)  # well past patience
        assert len(state.scheduler.waiting) == 1
        gate.set()
        r = await chat
        await first
    assert (r.status_code, r.headers["X-Via"], r.headers["X-Worker"]) == (200, "local", "worker-0")


@pytest.mark.anyio
async def test_stats_endpoint():
    async with call_gateway(recorder([]), states=STALE, fallback=fallback()) as gw:
        await gw.post("/v1/chat/completions", json=GOOD)
        r = await gw.get("/stats")
    s = r.json()["overflow"]
    assert (s["enabled"], s["sent"], s["ok"], s["by_reason"]) == (True, 1, 1, {"no_signal": 1})


@pytest.mark.anyio
async def test_mock_overflow_server_names_the_model_and_cap():
    ov = overflow.Overflow(ON, httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_overflow.app)))
    result = await ov.send(dict(GOOD, max_tokens=512), "queue_full")
    body = json.loads(result.answer.body)
    assert (body["model"], body["mock_max_tokens"]) == ("qwen-fallback", 64)


def test_settings_from_env():
    assert overflow.Settings.from_env({}) == overflow.Settings()
    s = overflow.Settings.from_env({
        "OVERFLOW_BASE_URL": " https://api.example.com/v1/ ", "OVERFLOW_MODEL": "m",
        "OVERFLOW_MAX_REQS": "5", "OVERFLOW_PATIENCE_S": "1.5", "OVERFLOW_MAX_TOKENS": "",
    })
    assert (s.base_url, s.max_requests, s.patience_s, s.max_tokens) == ("https://api.example.com/v1", 5, 1.5, 64)
    with pytest.raises(ValueError, match="OVERFLOW_MODEL"):
        overflow.Settings.from_env({"OVERFLOW_BASE_URL": "https://x"})


def test_leave_reasons_are_503s_or_unreachable():
    for reason in overflow.LEAVE_REASONS - {"worker_unreachable"}:
        assert admission.SHED_HTTP[reason][0] == 503
    # The other 503s are worker rules: they make a request wait in line, never reach a client.
    worker_rules = {"kv_pressure", "queue_depth", "no_headroom"}
    all_503 = {r for r, (status, _) in admission.SHED_HTTP.items() if status == 503}
    assert all_503 == (overflow.LEAVE_REASONS - {"worker_unreachable"}) | worker_rules


def test_overflow_module_knows_nothing_about_the_rest():
    """As in hers: the gateway decides when to call overflow."""
    src = (Path(__file__).resolve().parents[1] / "control" / "overflow.py").read_text()
    for name in ("admission", "routing", "scheduler", "guard", "superlinked"):
        assert f"import {name}" not in src and f"control.{name}" not in src


@pytest.mark.anyio
async def test_burst_bigger_than_the_cap_keeps_the_rest_in_line(monkeypatch):
    """4 chat requests reach their patience together with 2 calls left this minute:
    2 leave, 2 stay and are served locally. Nobody gets 503 queue_wait."""
    monkeypatch.setattr(scheduler, "DISCONNECT_CHECK_S", 0.02)
    settings = overflow.Settings(**{**ON.__dict__, "patience_s": 0.05, "per_minute": 2})
    transport, gate = blocked_worker()
    async with call_gateway(transport, states=(FRESH,), max_in_flight=1, fallback=fallback(settings)) as gw:
        state = gateway.app.state
        first = asyncio.create_task(gw.post("/v1/chat/completions", json=GOOD))
        await wait_until(lambda: state.workers[0].in_flight == 1)
        chats = [asyncio.create_task(gw.post("/v1/chat/completions", json=GOOD, headers={"X-Tenant": "chat"}))
                 for _ in range(4)]
        await wait_until(lambda: state.overflow.sent == 2 and len(state.scheduler.waiting) == 2)
        await asyncio.sleep(0.1)  # more checks; the two left in line stay
        assert len(state.scheduler.waiting) == 2
        gate.set()
        answers = await asyncio.gather(*chats)
        await first
    assert sorted(a.headers["X-Via"] for a in answers) == ["local", "local", "overflow", "overflow"]
    assert all(a.status_code == 200 for a in answers)


@pytest.mark.anyio
async def test_fallback_failure_after_leaving_the_line_is_503_queue_wait(monkeypatch):
    settings = overflow.Settings(**{**ON.__dict__, "patience_s": 0.05})
    ov = fallback(settings, answer=lambda req: httpx.Response(500, json={}))
    transport, gate = blocked_worker()
    async with call_gateway(transport, states=(FRESH,), max_in_flight=1, fallback=ov) as gw:
        state = gateway.app.state
        first = asyncio.create_task(gw.post("/v1/chat/completions", json=GOOD))
        await wait_until(lambda: state.workers[0].in_flight == 1)
        r = await gw.post("/v1/chat/completions", json=GOOD, headers={"X-Tenant": "chat"})
        gate.set()
        await first
    assert (r.status_code, r.json()["error"]["type"], r.headers["Retry-After"]) == (503, "queue_wait", "2")
    assert (r.headers["X-Overflow"], r.headers["X-Via"]) == ("error", "local")
    assert int(r.headers["X-Queue-Ms"]) >= 50
    assert (ov.sent, ov.errors) == (1, 1)


@pytest.mark.anyio
async def test_overflow_answers_say_how_long_they_waited():
    settings = overflow.Settings(**{**ON.__dict__, "patience_s": 0.05})
    transport, gate = blocked_worker()
    async with call_gateway(transport, states=(FRESH,), max_in_flight=1, fallback=fallback(settings)) as gw:
        state = gateway.app.state
        first = asyncio.create_task(gw.post("/v1/chat/completions", json=GOOD))
        await wait_until(lambda: state.workers[0].in_flight == 1)
        r = await gw.post("/v1/chat/completions", json=GOOD, headers={"X-Tenant": "chat"})
        gate.set()
        await first
    assert r.headers["X-Via"] == "overflow" and int(r.headers["X-Queue-Ms"]) >= 50


@pytest.mark.anyio
async def test_unreachable_worker_is_refunded_and_keeps_queue_header():
    def fail(req):
        raise httpx.ConnectError("refused", request=req)

    async with call_gateway(httpx.MockTransport(fail), states=(FRESH,), fallback=fallback()) as gw:
        r = await gw.post("/v1/chat/completions", json=GOOD)
        left = gateway.app.state.budget.left("default", time.time())
    assert r.headers["X-Via"] == "overflow" and r.headers["X-Queue-Ms"] == "0"
    assert left >= gateway.app.state.budget.capacity - 1  # charged 4 + 512, then refunded


@pytest.mark.anyio
async def test_client_cancelled_in_line_with_overflow_on_is_cleaned_up():
    settings = overflow.Settings(**{**ON.__dict__, "patience_s": 5})
    transport, gate = blocked_worker()
    async with call_gateway(transport, states=(FRESH,), max_in_flight=1, fallback=fallback(settings)) as gw:
        state = gateway.app.state
        first = asyncio.create_task(gw.post("/v1/chat/completions", json=GOOD))
        await wait_until(lambda: state.workers[0].in_flight == 1)
        chat = asyncio.create_task(gw.post("/v1/chat/completions", json=GOOD, headers={"X-Tenant": "chat"}))
        await wait_until(lambda: len(state.scheduler.waiting) == 1)
        chat.cancel()
        with pytest.raises(asyncio.CancelledError):
            await chat
        assert state.scheduler.waiting == [] and state.workers[0].in_flight == 1
        assert state.budget.left("chat", time.time()) >= state.budget.capacity - 1
        gate.set()
        await first


def test_bad_settings_fail_before_the_tokenizer_loads(monkeypatch):
    monkeypatch.setenv("OVERFLOW_BASE_URL", "http://fallback/v1")
    monkeypatch.delenv("OVERFLOW_MODEL", raising=False)
    monkeypatch.setattr(gateway.tokens, "load_counter", lambda: pytest.fail("tokenizer loaded first"))

    async def start():
        async with gateway.lifespan(gateway.app):
            pass

    with pytest.raises(ValueError, match="OVERFLOW_MODEL"):
        anyio.run(start)


@pytest.mark.parametrize("name, value", [("OVERFLOW_MAX_REQS", "-1"), ("OVERFLOW_TIMEOUT_S", "0"),
                                         ("OVERFLOW_ERRORS_TO_PAUSE", "0")])
def test_bad_numbers_are_refused(name, value):
    with pytest.raises(ValueError):
        overflow.Settings.from_env({name: value})


def test_shutdown_closes_the_overflow_client(monkeypatch):
    monkeypatch.setenv("OVERFLOW_BASE_URL", "http://fallback/v1")
    monkeypatch.setenv("OVERFLOW_MODEL", "m")
    monkeypatch.setattr(gateway.tokens, "load_counter", lambda: (lambda messages: 1))

    async def start_stop():
        async with gateway.lifespan(gateway.app):
            assert gateway.app.state.overflow.enabled
        return gateway.app.state.overflow.client.is_closed

    assert anyio.run(start_stop)
