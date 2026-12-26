"""Our gateway: guard each request, pick a worker, admit it, then forward it.

Request path: chat_completions() -> guard.inspect() -> count tokens
-> routing.pick() -> admission.admit() -> forward() -> worker. A background
task reads every worker's /metrics once a second (routing.poll()). The
priority queue goes between admission and forward() in a later step.

The forwarding pattern (one shared httpx client, send, return the worker's
body and status) is adapted from the instructor's Class 5 gateway:
reference/class5/gateway.py, lifespan() and _proxy().
"""

from __future__ import annotations

import asyncio
import os
import time
from contextlib import asynccontextmanager, suppress

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from control import admission, guard, routing, tokens

WORKER_URLS = os.environ.get("WORKER_URLS", "http://127.0.0.1:8000,http://127.0.0.1:8001")
# Tokens each worker's KV cache holds. Placeholder until we read the number
# vLLM prints at startup ("GPU KV cache size: ... tokens").
KV_CAPACITY_TOKENS = int(os.environ.get("KV_CAPACITY_TOKENS", "100000"))
TENANT_HEADER = "x-tenant"  # who is asking, for per-tenant budgets
WORKER_HEADER = "X-Worker"  # added to every answer: which worker handled it


def make_workers(urls: str = WORKER_URLS) -> list[routing.Worker]:
    clean = [u.strip().rstrip("/") for u in urls.split(",") if u.strip()]
    if not clean:
        raise ValueError("WORKER_URLS is empty; set at least one worker URL")
    return [routing.Worker(name=f"worker-{i}", url=u) for i, u in enumerate(clean)]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # One HTTP client for the whole server, so connections to workers are reused.
    app.state.client = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=30.0))
    app.state.count_tokens = tokens.load_counter()  # loads the tokenizer once
    app.state.budget = admission.TenantBudget()
    app.state.workers = make_workers()
    # Its own client, so long generations can't use up the connections /metrics reads need.
    scraper = httpx.AsyncClient()
    poller = asyncio.create_task(routing.poll(scraper, app.state.workers, KV_CAPACITY_TOKENS))
    try:
        yield
    finally:
        poller.cancel()
        with suppress(asyncio.CancelledError):
            await poller
        await scraper.aclose()
        await app.state.client.aclose()


app = FastAPI(title="Final project gateway", lifespan=lifespan)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    try:
        body = await request.json()
    except ValueError:
        return reject(400, "bad_json", "request body must be JSON")
    if not isinstance(body, dict):
        return reject(400, "bad_json", "request body must be a JSON object")

    check = guard.inspect(body)
    if not check.ok:
        return reject(check.status, check.reason, check.message)
    payload = check.payload
    prompt_tokens = request.app.state.count_tokens(payload["messages"])
    now = time.time()

    worker = routing.pick(
        request.app.state.workers,
        prompt_tokens=prompt_tokens,
        max_tokens=payload["max_tokens"],
        now=now,
    )
    decision = admission.admit(
        worker.state if worker else None,
        request.app.state.budget,
        tenant=request.headers.get(TENANT_HEADER, "default"),
        prompt_tokens=prompt_tokens,
        max_tokens=payload["max_tokens"],
        now=now,
    )
    if not decision.ok or worker is None:  # admit() always refuses when worker is None
        return reject(decision.status, decision.reason, decision.message, decision.retry_after_s)

    return await forward(request.app.state.client, worker, payload)


async def forward(client: httpx.AsyncClient, worker: routing.Worker, payload: dict) -> Response:
    """Send the request to the worker and pass its answer back unchanged."""
    worker.in_flight += 1
    try:
        resp = await client.post(f"{worker.url}/v1/chat/completions", json=payload)
    except httpx.ConnectError:
        worker.state = None  # no traffic until its /metrics answers again
        answer = reject(502, "worker_unreachable", f"cannot reach {worker.name} at {worker.url}")
    except httpx.ConnectTimeout:
        worker.state = None  # same: we never got a connection
        answer = reject(504, "worker_timeout", f"{worker.name} did not accept a connection in time")
    except httpx.TimeoutException:
        answer = reject(504, "worker_timeout", f"{worker.name} did not answer in time")
    except httpx.HTTPError as exc:  # e.g. the worker dropped the connection mid-answer
        answer = reject(502, "worker_error", f"{worker.name} request failed: {type(exc).__name__}")
    else:
        answer = Response(
            content=resp.content,
            status_code=resp.status_code,
            media_type=resp.headers.get("content-type"),
        )
    finally:
        worker.in_flight -= 1
    answer.headers[WORKER_HEADER] = worker.name
    return answer


def reject(status: int, reason: str, message: str, retry_after_s: int | None = None) -> JSONResponse:
    """OpenAI-style error body; `type` carries our reason code."""
    headers = {"Retry-After": str(retry_after_s)} if retry_after_s is not None else None
    return JSONResponse({"error": {"type": reason, "message": message}}, status_code=status, headers=headers)
