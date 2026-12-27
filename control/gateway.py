"""Our gateway: guard each request, admit it, hold it in the priority line, then forward it.

Request path: chat_completions() -> guard.inspect() -> count tokens
-> admission.admit() -> scheduler (wait in line; routing.pick() and
admission.check_worker() choose the worker) -> forward() -> worker.
A refusal for load (a 503, or 502 worker_unreachable) goes to the fallback
model instead when overflow is on and under its caps (control/overflow.py).
Background tasks read every worker's /metrics once a second (routing.poll()),
re-check the line every 50 ms (Scheduler.run()), warm up cold workers
before they get traffic (control/warmup.py, Warmup.run()), and ramp a
worker that has just come back from a few slots to the full limit
(control/ramp.py, Ramp.run()).
GET /metrics is our Prometheus scrape (control/metrics.py): every answer
counted by stage, reason and worker, plus the line and each worker's state.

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

from control import admission, guard, metrics, overflow, ramp, routing, scheduler, tokens, warmup

WORKER_URLS = os.environ.get("WORKER_URLS", "http://127.0.0.1:8000,http://127.0.0.1:8001")
# Tokens each worker's KV cache holds. Placeholder until we read the number
# vLLM prints at startup ("GPU KV cache size: ... tokens").
KV_CAPACITY_TOKENS = int(os.environ.get("KV_CAPACITY_TOKENS", "100000"))
# Tenants whose requests are interactive (10 s budget); everyone else is batch (30 s).
INTERACTIVE_TENANTS = os.environ.get("INTERACTIVE_TENANTS", "chat")
MAX_IN_FLIGHT = int(os.environ.get("MAX_IN_FLIGHT", str(scheduler.MAX_IN_FLIGHT)))
TENANT_HEADER = "x-tenant"  # who is asking, for per-tenant budgets and class
WORKER_HEADER = "X-Worker"  # added to every answer: which worker handled it
QUEUE_HEADER = "X-Queue-Ms"  # time in line, on every answer for a request that joined the line (worker, drop or fallback)
REASON_HEADER = "X-Reason"  # on every refusal we make: its reason code, as in the error body


def interactive_set(names: str = INTERACTIVE_TENANTS) -> frozenset[str]:
    return frozenset(n.strip() for n in names.split(",") if n.strip())


def make_workers(urls: str = WORKER_URLS) -> list[routing.Worker]:
    clean = [u.strip().rstrip("/") for u in urls.split(",") if u.strip()]
    if not clean:
        raise ValueError("WORKER_URLS is empty; set at least one worker URL")
    return [routing.Worker(name=f"worker-{i}", url=u) for i, u in enumerate(clean)]


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = overflow.Settings.from_env()  # first, so a bad setting fails before any download
    warm_settings = warmup.Settings.from_env()
    ramp_settings = ramp.Settings.from_env()
    # One HTTP client for the whole server, so connections to workers are reused.
    app.state.client = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=30.0))
    app.state.count_tokens = tokens.load_counter()  # loads the tokenizer once
    app.state.budget = admission.TenantBudget()
    app.state.workers = make_workers()
    app.state.interactive = interactive_set()
    app.state.scheduler = scheduler.Scheduler(
        app.state.workers, app.state.budget, max_in_flight=MAX_IN_FLIGHT
    )
    # Its own client: the fallback's timeout is shorter than a worker's.
    app.state.overflow = overflow.Overflow(settings, httpx.AsyncClient())
    # Its own client, so long generations can't use up the connections /metrics reads need.
    scraper = httpx.AsyncClient()
    # Its own client too: practice requests shouldn't take user connections.
    app.state.warmup = warmup.Warmup(warm_settings, app.state.workers, httpx.AsyncClient())
    app.state.ramp = ramp.Ramp(ramp_settings, app.state.workers, full=MAX_IN_FLIGHT)
    app.state.metrics = metrics.Metrics(app.state)
    tasks = [
        asyncio.create_task(routing.poll(scraper, app.state.workers, KV_CAPACITY_TOKENS)),
        asyncio.create_task(app.state.scheduler.run()),
        asyncio.create_task(app.state.warmup.run()),
        asyncio.create_task(app.state.ramp.run()),
    ]
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()
        for task in tasks:
            with suppress(asyncio.CancelledError):
                await task
        await app.state.warmup.stop()
        await app.state.warmup.client.aclose()
        await scraper.aclose()
        await app.state.overflow.client.aclose()
        await app.state.client.aclose()


app = FastAPI(title="Final project gateway", lifespan=lifespan)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    started = time.time()
    state = request.app.state
    # serve() moves stage forward and sets the worker; read back for the count.
    request.state.stage, request.state.worker = "guard", None
    priority = priority_of(state, request.headers.get(TENANT_HEADER, "default"))
    try:
        answer = await serve(request)
    except Exception:  # FastAPI answers 500; count it before it does
        state.metrics.answer(stage=request.state.stage, reason=metrics.CRASH, code=500, via="local",
                             priority=priority, worker=request.state.worker, seconds=time.time() - started)
        raise
    via = answer.headers.setdefault(overflow.VIA_HEADER, "local")
    # An overflow answer is counted under the refusal it replaced.
    why = answer.headers.get(overflow.REASON_HEADER if via == "overflow" else REASON_HEADER)
    state.metrics.answer(
        stage=request.state.stage, reason=metrics.reason_of(answer.status_code, why),
        code=answer.status_code, via=via, priority=priority,
        worker=request.state.worker, seconds=time.time() - started,
    )
    return answer


@app.get("/metrics")
async def prometheus_metrics(request: Request) -> Response:
    return Response(request.app.state.metrics.render(), media_type=metrics.CONTENT_TYPE_LATEST)


def priority_of(state, tenant: str) -> str:
    return scheduler.INTERACTIVE if tenant in state.interactive else scheduler.BATCH


@app.get("/stats")
async def stats(request: Request) -> dict:
    state = request.app.state
    return {"overflow": state.overflow.stats(), "warmup": state.warmup.stats(), "ramp": state.ramp.stats()}


async def serve(request: Request) -> Response:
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

    request.state.stage = "admit"
    decision = admission.admit(
        state.budget,
        tenant=tenant,
        prompt_tokens=prompt_tokens,
        max_tokens=payload["max_tokens"],
        have_signal=bool(routing.fresh(state.workers, now)),
        have_warm=bool(routing.ready(state.workers, now)),
        now=now,
    )
    if not decision.ok:
        return await refuse_or_overflow(state, payload, decision)

    request.state.stage = "queue"
    ticket = state.scheduler.submit(
        tenant=tenant,
        priority=priority_of(state, tenant),
        prompt_tokens=prompt_tokens,
        max_tokens=payload["max_tokens"],
        now=now,
    )
    if isinstance(ticket, admission.Decision):
        return await refuse_or_overflow(state, payload, ticket)
    fallback = state.overflow
    early = ticket.priority == scheduler.INTERACTIVE and fallback.enabled
    outcome = await state.scheduler.wait(
        ticket, request.is_disconnected,
        leave_after_s=fallback.settings.patience_s if early else None,
        may_leave=lambda: fallback.reserve("queue_wait") is None,
    )
    if outcome is None:  # the client left while waiting; nobody reads this
        state.metrics.queued(ticket.priority, "gone", time.time() - ticket.arrived)
        return reject(499, "client_gone", "client disconnected while waiting in line")
    if isinstance(outcome, admission.Decision):
        waited_ms = int((time.time() - ticket.arrived) * 1000)
        state.metrics.queued(ticket.priority, "dropped", waited_ms / 1000)
        return await refuse_or_overflow(state, payload, outcome, queue_ms=waited_ms)
    state.metrics.queued(ticket.priority, "sent", ticket.queue_ms / 1000)
    request.state.stage, request.state.worker = "worker", outcome.name

    try:
        answer, failure = await forward(state.client, outcome, payload)
    finally:
        state.scheduler.release(outcome)
    if failure == "worker_unreachable":  # never reached the worker: tokens back, as the line does
        state.budget.refund(tenant, ticket.cost, time.time())
    if failure is not None:
        answer = await overflow_or(state, payload, failure, answer)
    answer.headers[QUEUE_HEADER] = str(ticket.queue_ms)
    return answer


async def refuse_or_overflow(
    state, payload: dict, decision: admission.Decision, queue_ms: int | None = None,
) -> Response:
    answer = await overflow_or(state, payload, decision.reason, refuse(decision))
    if queue_ms is not None:  # it was in line: say how long
        answer.headers[QUEUE_HEADER] = str(queue_ms)
    return answer


async def overflow_or(state, payload: dict, reason: str, local: Response) -> Response:
    """The fallback's answer if `reason` may leave and overflow takes it;
    otherwise the local refusal, marked with why it stayed. A queue_wait
    request already took its call under the caps when it left the line."""
    if reason not in overflow.LEAVE_REASONS:
        return local
    result = await state.overflow.send(payload, reason, reserved=reason == "queue_wait")
    if result.answer is not None:
        return result.answer
    local.headers[overflow.SKIP_HEADER] = result.note
    return local


async def forward(
    client: httpx.AsyncClient, worker: routing.Worker, payload: dict,
) -> tuple[Response, str | None]:
    """Send the request to the worker and pass its answer back unchanged, with
    our reason code if it failed (None if the worker answered at all).
    The scheduler counts it in worker.in_flight before this and releases it after."""
    failure = None
    try:
        resp = await client.post(f"{worker.url}/v1/chat/completions", json=payload)
    except httpx.ConnectError:
        worker.state = None  # no traffic until its /metrics answers again
        failure = "worker_unreachable"
        answer = reject(502, failure, f"cannot reach {worker.name} at {worker.url}")
    except httpx.ConnectTimeout:
        worker.state = None  # same: we never got a connection
        failure = "worker_timeout"
        answer = reject(504, failure, f"{worker.name} did not accept a connection in time")
    except httpx.TimeoutException:
        failure = "worker_timeout"
        answer = reject(504, failure, f"{worker.name} did not answer in time")
    except httpx.HTTPError as exc:  # e.g. the worker dropped the connection mid-answer
        failure = "worker_error"
        answer = reject(502, failure, f"{worker.name} request failed: {type(exc).__name__}")
    else:
        answer = Response(
            content=resp.content,
            status_code=resp.status_code,
            media_type=resp.headers.get("content-type"),
        )
    answer.headers[WORKER_HEADER] = worker.name
    return answer, failure


def refuse(decision: admission.Decision) -> JSONResponse:
    return reject(decision.status, decision.reason, decision.message, decision.retry_after_s)


def reject(status: int, reason: str, message: str, retry_after_s: int | None = None) -> JSONResponse:
    """OpenAI-style error body; `type` carries our reason code, as does X-Reason."""
    headers = {REASON_HEADER: reason}
    if retry_after_s is not None:
        headers["Retry-After"] = str(retry_after_s)
    return JSONResponse({"error": {"type": reason, "message": message}}, status_code=status, headers=headers)
