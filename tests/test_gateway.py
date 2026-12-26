"""The gateway end to end, in-process: no ports, no GPU."""

import httpx
import pytest

from cluster import mock_worker
from control import admission, gateway

GOOD = {"model": "texttinyllama", "messages": [{"role": "user", "content": "What is prefill?"}]}


def call_gateway(worker_transport: httpx.AsyncBaseTransport, tokens_per_min: int = 10_000) -> httpx.AsyncClient:
    """Set up the gateway's state the way lifespan() does, with a stand-in token counter
    (4 characters per token) so tests need no tokenizer. Return a client for the gateway."""
    gateway.app.state.client = httpx.AsyncClient(transport=worker_transport)
    gateway.app.state.count_tokens = lambda messages: sum(len(m["content"]) for m in messages) // 4
    gateway.app.state.budget = admission.TenantBudget(tokens_per_min)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway.app), base_url="http://gw")


@pytest.mark.anyio
async def test_good_request_reaches_mock_worker():
    async with call_gateway(httpx.ASGITransport(app=mock_worker.app)) as gw:
        r = await gw.post("/v1/chat/completions", json=GOOD)
    assert r.status_code == 200
    assert "Mock worker received your prompt" in r.json()["choices"][0]["message"]["content"]


@pytest.mark.anyio
async def test_rejected_request_never_reaches_worker():
    calls = []
    worker = httpx.MockTransport(lambda req: calls.append(req) or httpx.Response(200, json={}))
    async with call_gateway(worker) as gw:
        r = await gw.post("/v1/chat/completions", json={**GOOD, "model": "gpt-5"})
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "model_not_allowed"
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


@pytest.mark.anyio
async def test_worker_error_status_passes_through():
    worker = httpx.MockTransport(lambda req: httpx.Response(503, json={"error": "busy"}))
    async with call_gateway(worker) as gw:
        r = await gw.post("/v1/chat/completions", json=GOOD)
    assert r.status_code == 503


@pytest.mark.anyio
async def test_over_budget_is_429_with_retry_after_and_never_reaches_worker():
    calls = []
    worker = httpx.MockTransport(lambda req: calls.append(req) or httpx.Response(200, json={}))
    async with call_gateway(worker, tokens_per_min=600) as gw:  # one request costs 4 + 512 tokens
        first = await gw.post("/v1/chat/completions", json=GOOD, headers={"X-Tenant": "batch"})
        second = await gw.post("/v1/chat/completions", json=GOOD, headers={"X-Tenant": "batch"})
        other = await gw.post("/v1/chat/completions", json=GOOD, headers={"X-Tenant": "interactive"})
    assert first.status_code == 200 and other.status_code == 200
    assert second.status_code == 429
    assert second.json()["error"]["type"] == "tenant_tokens"
    assert second.headers["Retry-After"] == "2"
    assert len(calls) == 2
