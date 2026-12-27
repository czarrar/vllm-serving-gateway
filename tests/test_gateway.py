"""The gateway end to end, in-process: no ports, no GPU."""

import asyncio
import json
import time

import anyio
import httpx
import pytest

from cluster import mock_worker
from control import admission, gateway, metrics, overflow, ramp, routing, scheduler, warmup

GOOD = {"model": "texttinyllama", "messages": [{"role": "user", "content": "What is prefill?"}]}
FRESH = object()  # stands for "fresh numbers, idle worker" in call_gateway()
METRICS_IDLE = "vllm:num_requests_running 0\nvllm:num_requests_waiting 0\nvllm:kv_cache_usage_perc 0\n"


def idle(**changes) -> admission.WorkerState:
    return admission.WorkerState(**{"kv_capacity_tokens": 100_000, "measured_at": time.time(), **changes})


def call_gateway(
    worker_transport: httpx.AsyncBaseTransport,
    tokens_per_min: int = 10_000,
    states=(FRESH, FRESH),
    max_in_flight: int = scheduler.MAX_IN_FLIGHT,
    fallback: overflow.Overflow | None = None,
    warm: warmup.Settings | None = None,
) -> httpx.AsyncClient:
    """Set up the gateway's state the way lifespan() does, minus the background
    tasks (/metrics poller, line re-check): workers (http://w0, http://w1, ...)
    with the given numbers, and a stand-in token counter (4 characters per
    token) so tests need no tokenizer. Tenant "chat" is interactive. Overflow
    is off unless `fallback` is given; warmup is off (every worker warm)
    unless `warm` settings are given; the ramp is off (full slots). Return a
    client for the gateway."""
    state = gateway.app.state
    state.client = httpx.AsyncClient(transport=worker_transport)
    state.count_tokens = lambda messages: sum(len(m["content"]) for m in messages) // 4
    state.budget = admission.TenantBudget(tokens_per_min)
    state.workers = [
        routing.Worker(f"worker-{i}", f"http://w{i}", idle() if s is FRESH else s)
        for i, s in enumerate(states)
    ]
    state.interactive = frozenset({"chat"})
    state.scheduler = scheduler.Scheduler(state.workers, state.budget, max_in_flight=max_in_flight)
    state.warmup = warmup.Warmup(warm or warmup.Settings(enabled=False), state.workers)
    state.ramp = ramp.Ramp(ramp.Settings(enabled=False), state.workers, full=max_in_flight)
    state.overflow = fallback or overflow.Overflow(  # off; a mock client, so nothing to close
        overflow.Settings(), httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(500))))
    state.metrics = metrics.Metrics(state)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway.app), base_url="http://gw")


def recorder(calls: list) -> httpx.MockTransport:
    """A worker that answers 200 and remembers which host each request went to."""
    return httpx.MockTransport(lambda req: calls.append(req.url.host) or httpx.Response(200, json={}))


@pytest.mark.anyio
async def test_good_request_reaches_mock_worker():
    async with call_gateway(httpx.ASGITransport(app=mock_worker.app)) as gw:
        r = await gw.post("/v1/chat/completions", json=GOOD)
    assert r.status_code == 200
    assert "Mock worker received your prompt" in r.json()["choices"][0]["message"]["content"]
    assert r.headers["X-Worker"] == "worker-0"


@pytest.mark.anyio
async def test_rejected_request_never_reaches_worker():
    calls = []
    async with call_gateway(recorder(calls)) as gw:
        r = await gw.post("/v1/chat/completions", json={**GOOD, "model": "gpt-5"})
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "model_not_allowed"
    assert calls == []


@pytest.mark.anyio
async def test_worker_gets_one_capped_output_limit():
    bodies = []

    def keep(req):
        bodies.append(json.loads(req.content))
        return httpx.Response(200, json={})

    async with call_gateway(httpx.MockTransport(keep)) as gw:
        both = await gw.post("/v1/chat/completions", json={**GOOD, "max_tokens": 10, "max_completion_tokens": 9_999})
        alone = await gw.post("/v1/chat/completions", json={**GOOD, "max_completion_tokens": 30})
    assert both.status_code == alone.status_code == 200
    assert [b["max_tokens"] for b in bodies] == [512, 30]
    assert all("max_completion_tokens" not in b for b in bodies)


@pytest.mark.anyio
async def test_infinite_max_tokens_is_a_400_not_a_crash():
    calls = []
    body = '{"model": "texttinyllama", "messages": [{"role": "user", "content": "hi"}], "max_tokens": Infinity}'
    async with call_gateway(recorder(calls)) as gw:
        r = await gw.post("/v1/chat/completions", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "bad_max_tokens"
    assert calls == []


@pytest.mark.anyio
async def test_several_answers_never_reach_worker():
    calls = []
    async with call_gateway(recorder(calls)) as gw:
        r = await gw.post("/v1/chat/completions", json={**GOOD, "n": 2})
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "n_not_supported"
    assert calls == []


@pytest.mark.parametrize(
    "error, status, reason",
    [
        (httpx.ConnectError, 502, "worker_unreachable"),
        (httpx.ReadTimeout, 504, "worker_timeout"),
        (httpx.RemoteProtocolError, 502, "worker_error"),
    ],
)
@pytest.mark.anyio
async def test_worker_failures_return_our_error(error, status, reason):
    def fail(req):
        raise error("worker failed", request=req)

    async with call_gateway(httpx.MockTransport(fail)) as gw:
        r = await gw.post("/v1/chat/completions", json=GOOD)
    assert r.status_code == status
    assert r.json()["error"]["type"] == reason
    assert r.headers["X-Worker"] == "worker-0"
    assert gateway.app.state.workers[0].in_flight == 0


@pytest.mark.anyio
async def test_worker_error_status_passes_through():
    worker = httpx.MockTransport(lambda req: httpx.Response(503, json={"error": "busy"}))
    async with call_gateway(worker) as gw:
        r = await gw.post("/v1/chat/completions", json=GOOD)
    assert r.status_code == 503


@pytest.mark.anyio
async def test_over_budget_is_429_with_retry_after_and_never_reaches_worker():
    calls = []
    async with call_gateway(recorder(calls), tokens_per_min=600) as gw:  # one request costs 4 + 512 tokens
        first = await gw.post("/v1/chat/completions", json=GOOD, headers={"X-Tenant": "batch"})
        second = await gw.post("/v1/chat/completions", json=GOOD, headers={"X-Tenant": "batch"})
        other = await gw.post("/v1/chat/completions", json=GOOD, headers={"X-Tenant": "interactive"})
    assert first.status_code == 200 and other.status_code == 200
    assert second.status_code == 429
    assert second.json()["error"]["type"] == "tenant_tokens"
    assert second.headers["Retry-After"] == "2"
    assert len(calls) == 2


@pytest.mark.anyio
async def test_goes_to_less_loaded_worker():
    calls = []
    async with call_gateway(recorder(calls), states=(idle(running=40), idle())) as gw:
        r = await gw.post("/v1/chat/completions", json=GOOD)
    assert r.headers["X-Worker"] == "worker-1"
    assert calls == ["w1"]


@pytest.mark.anyio
async def test_worker_without_numbers_gets_no_traffic():
    calls = []
    async with call_gateway(recorder(calls), states=(None, FRESH)) as gw:
        r = await gw.post("/v1/chat/completions", json=GOOD)
    assert r.headers["X-Worker"] == "worker-1"
    assert calls == ["w1"]


@pytest.mark.anyio
async def test_no_fresh_numbers_anywhere_is_503_no_signal():
    calls = []
    stale = idle(measured_at=time.time() - admission.STALE_S - 1)
    async with call_gateway(recorder(calls), states=(None, stale)) as gw:
        r = await gw.post("/v1/chat/completions", json=GOOD)
    assert (r.status_code, r.json()["error"]["type"]) == (503, "no_signal")
    assert r.headers["Retry-After"] == "1"
    assert calls == []


@pytest.mark.anyio
async def test_burst_between_metric_reads_spreads_across_workers():
    """Both workers look idle; the second request must see the first one in flight."""
    calls = []
    both_arrived = asyncio.Event()

    async def slow_worker(req):
        calls.append(req.url.host)
        if len(calls) == 2:
            both_arrived.set()
        await both_arrived.wait()
        return httpx.Response(200, json={})

    async with call_gateway(httpx.MockTransport(slow_worker)) as gw:
        with anyio.fail_after(5):
            answers = await asyncio.gather(
                *(gw.post("/v1/chat/completions", json=GOOD) for _ in range(2))
            )
    assert sorted(a.headers["X-Worker"] for a in answers) == ["worker-0", "worker-1"]
    assert [w.in_flight for w in gateway.app.state.workers] == [0, 0]


@pytest.mark.parametrize(
    "error, status",
    [(httpx.ConnectError, 502), (httpx.ConnectTimeout, 504)],
)
@pytest.mark.anyio
async def test_failed_connection_takes_worker_out_until_next_read(error, status):
    w0_down = True

    def worker(req):
        if req.url.host == "w0" and w0_down:
            raise error("no connection", request=req)
        if req.url.path == "/metrics":
            return httpx.Response(200, text=METRICS_IDLE)
        return httpx.Response(200, json={})

    async with call_gateway(httpx.MockTransport(worker)) as gw:
        first = await gw.post("/v1/chat/completions", json=GOOD)
        second = await gw.post("/v1/chat/completions", json=GOOD)
        assert (first.status_code, first.headers["X-Worker"]) == (status, "worker-0")
        assert (second.status_code, second.headers["X-Worker"]) == (200, "worker-1")
        assert gateway.app.state.workers[0].state is None

        w0_down = False  # worker-0 comes back; its next /metrics read lets it in again
        await routing.scrape(gateway.app.state.client, gateway.app.state.workers[0], 100_000)
        third = await gw.post("/v1/chat/completions", json=GOOD)
    assert (third.status_code, third.headers["X-Worker"]) == (200, "worker-0")


def test_empty_worker_urls_fail_at_startup():
    with pytest.raises(ValueError, match="WORKER_URLS"):
        gateway.make_workers(" , ")


def test_make_workers_reads_comma_separated_urls():
    workers = gateway.make_workers(" http://a:8000/ , http://b:8001,")
    assert [(w.name, w.url) for w in workers] == [("worker-0", "http://a:8000"), ("worker-1", "http://b:8001")]


def ask(content: str) -> dict:
    return {**GOOD, "messages": [{"role": "user", "content": content}]}


async def wait_until(check, timeout_s=2.0):
    with anyio.fail_after(timeout_s):
        while not check():
            await asyncio.sleep(0.005)


@pytest.mark.anyio
async def test_interactive_tenant_jumps_the_line():
    """One worker, one slot: while the first request runs, a batch request and then a
    chat request wait. When the slot frees, chat goes first."""
    order, gate = [], asyncio.Event()

    async def worker(req):
        order.append(req.content.decode())
        await gate.wait()
        return httpx.Response(200, json={})

    async with call_gateway(httpx.MockTransport(worker), states=(FRESH,), max_in_flight=1) as gw:
        line = gateway.app.state.scheduler
        first = asyncio.create_task(gw.post("/v1/chat/completions", json=ask("first")))
        await wait_until(lambda: len(order) == 1)
        batch = asyncio.create_task(
            gw.post("/v1/chat/completions", json=ask("batch"), headers={"X-Tenant": "evals"}))
        await wait_until(lambda: len(line.waiting) == 1)
        chat = asyncio.create_task(
            gw.post("/v1/chat/completions", json=ask("chat"), headers={"X-Tenant": "chat"}))
        await wait_until(lambda: len(line.waiting) == 2)
        gate.set()
        answers = await asyncio.gather(first, batch, chat)
    assert [a.status_code for a in answers] == [200, 200, 200]
    assert ["first" in o for o in order] == [True, False, False]
    assert "chat" in order[1] and "batch" in order[2]
    assert int(answers[2].headers["X-Queue-Ms"]) >= 0
    assert gateway.app.state.workers[0].in_flight == 0


@pytest.mark.anyio
async def test_full_line_is_503_queue_full():
    gate = asyncio.Event()

    async def worker(req):
        await gate.wait()
        return httpx.Response(200, json={})

    async with call_gateway(httpx.MockTransport(worker), states=(FRESH,), max_in_flight=1) as gw:
        line = gateway.app.state.scheduler
        line.max_queue = 1
        held = [asyncio.create_task(gw.post("/v1/chat/completions", json=GOOD)) for _ in range(2)]
        await wait_until(lambda: len(line.waiting) == 1)
        r = await gw.post("/v1/chat/completions", json=GOOD)
        gate.set()
        await asyncio.gather(*held)
    assert (r.status_code, r.json()["error"]["type"], r.headers["Retry-After"]) == (503, "queue_full", "2")


@pytest.mark.anyio
async def test_answer_carries_time_in_line():
    async with call_gateway(recorder([])) as gw:
        r = await gw.post("/v1/chat/completions", json=GOOD)
    assert r.headers["X-Queue-Ms"] == "0"


def test_interactive_tenants_read_from_comma_list():
    assert gateway.interactive_set(" chat, rag ,,") == frozenset({"chat", "rag"})


@pytest.mark.anyio
async def test_client_that_disconnects_in_line_is_taken_out(monkeypatch):
    """Raw ASGI call: the client sends its body, then hangs up while waiting for a slot."""
    monkeypatch.setattr(scheduler, "DISCONNECT_CHECK_S", 0.01)
    gate = asyncio.Event()

    async def worker(req):
        await gate.wait()
        return httpx.Response(200, json={})

    async with call_gateway(httpx.MockTransport(worker), states=(FRESH,), max_in_flight=1) as gw:
        state = gateway.app.state
        first = asyncio.create_task(gw.post("/v1/chat/completions", json=GOOD))
        await wait_until(lambda: state.workers[0].in_flight == 1)

        body = httpx.Request("POST", "http://gw", json=GOOD).read()
        messages = [{"type": "http.request", "body": body, "more_body": False}]
        hung_up = asyncio.Event()

        async def receive():
            if messages:
                return messages.pop(0)
            await hung_up.wait()
            return {"type": "http.disconnect"}

        sent = []

        async def send(message):
            sent.append(message)

        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
            "scheme": "http", "path": "/v1/chat/completions", "raw_path": b"/v1/chat/completions",
            "query_string": b"", "root_path": "", "headers": [(b"content-type", b"application/json")],
            "client": ("test", 1), "server": ("gw", 80),
        }
        call = asyncio.create_task(gateway.app(scope, receive, send))
        await wait_until(lambda: len(state.scheduler.waiting) == 1)
        left = state.budget.left("default", time.time())  # after it was charged
        hung_up.set()
        with anyio.fail_after(2):
            await call
        assert state.scheduler.waiting == []
        assert state.workers[0].in_flight == 1  # only the first request's slot
        assert state.budget.left("default", time.time()) >= left + 4 + 512
        gate.set()
        await first
