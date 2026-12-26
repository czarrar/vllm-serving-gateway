"""Our gateway: guard each request, admit it, hold it in the priority line, then forward it.

Request path: chat_completions() -> guard.inspect() -> count tokens
-> admission.admit() -> scheduler (wait in line; routing.pick() and
admission.check_worker() choose the worker) -> forward() -> worker.
Background tasks read every worker's /metrics once a second (routing.poll())
and re-check the line every 50 ms (Scheduler.run()).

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

from control import admission, guard, routing, scheduler, tokens

WORKER_URLS = os.environ.get("WORKER_URLS", "http://127.0.0.1:8000,http://127.0.0.1:8001")
# Tokens each worker's KV cache holds. Placeholder until we read the number
# vLLM prints at startup ("GPU KV cache size: ... tokens").
KV_CAPACITY_TOKENS = int(os.environ.get("KV_CAPACITY_TOKENS", "100000"))
# Tenants whose requests are interactive (10 s budget); everyone else is batch (30 s).
INTERACTIVE_TENANTS = os.environ.get("INTERACTIVE_TENANTS", "chat")
MAX_IN_FLIGHT = int(os.environ.get("MAX_IN_FLIGHT", str(scheduler.MAX_IN_FLIGHT)))
TENANT_HEADER = "x-tenant"  # who is asking, for per-tenant budgets and class
WORKER_HEADER = "X-Worker"  # added to every answer: which worker handled it
QUEUE_HEADER = "X-Queue-Ms"  # added to every forwarded request's answer (our 502/504 too): time in line


def interactive_set(names: str = INTERACTIVE_TENANTS) -> frozenset[str]:
    return frozenset(n.strip() for n in names.split(",") if n.strip())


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
    app.state.interactive = interactive_set()
    app.state.scheduler = scheduler.Scheduler(
        app.state.workers, app.state.budget, max_in_flight=MAX_IN_FLIGHT
    )
    # Its own client, so long generations can't use up the connections /metrics reads need.
    scraper = httpx.AsyncClient()
    tasks = [
        asyncio.create_task(routing.poll(scraper, app.state.workers, KV_CAPACITY_TOKENS)),
        asyncio.create_task(app.state.scheduler.run()),
    ]
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()
        for task in tasks:
            with suppress(asyncio.CancelledError):
                await task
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
    state = request.app.state
    prompt_tokens = state.count_tokens(payload["messages"])
    tenant = request.headers.get(TENANT_HEADER, "default")
    now = time.time()

    decision = admission.admit(
        state.budget,
        tenant=tenant,
        prompt_tokens=prompt_tokens,
        max_tokens=payload["max_tokens"],
        have_signal=bool(routing.fresh(state.workers, now)),
        now=now,
    )
    if not decision.ok:
        return refuse(decision)

    ticket = state.scheduler.submit(
        tenant=tenant,
        priority=scheduler.INTERACTIVE if tenant in state.interactive else scheduler.BATCH,
        prompt_tokens=prompt_tokens,
        max_tokens=payload["max_tokens"],
        now=now,
    )
    if isinstance(ticket, admission.Decision):
        return refuse(ticket)
    outcome = await state.scheduler.wait(ticket, request.is_disconnected)
    if outcome is None:  # the client left while waiting; nobody reads this
        return reject(499, "client_gone", "client disconnected while waiting in line")
    if isinstance(outcome, admission.Decision):
        return refuse(outcome)

    try:
        answer = await forward(state.client, outcome, payload)
    finally:
        state.scheduler.release(outcome)
    answer.headers[QUEUE_HEADER] = str(ticket.queue_ms)
    return answer


async def forward(client: httpx.AsyncClient, worker: routing.Worker, payload: dict) -> Response:
    """Send the request to the worker and pass its answer back unchanged.
    The scheduler counts it in worker.in_flight before this and releases it after."""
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
    answer.headers[WORKER_HEADER] = worker.name
    return answer


def refuse(decision: admission.Decision) -> JSONResponse:
    return reject(decision.status, decision.reason, decision.message, decision.retry_after_s)


def reject(status: int, reason: str, message: str, retry_after_s: int | None = None) -> JSONResponse:
    """OpenAI-style error body; `type` carries our reason code."""
    headers = {"Retry-After": str(retry_after_s)} if retry_after_s is not None else None
    return JSONResponse({"error": {"type": reason, "message": message}}, status_code=status, headers=headers)
