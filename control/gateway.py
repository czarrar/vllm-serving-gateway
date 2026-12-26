"""Our gateway: guard each request, admit it, then forward it to one vLLM worker.

Request path: chat_completions() -> guard.inspect() -> count tokens
-> admission.admit() -> forward() -> worker. Routing across two workers and
the priority queue go between admission and forward() in later steps.

The forwarding pattern (one shared httpx client, send, return the worker's
body and status) is adapted from the instructor's Class 5 gateway:
reference/class5/gateway.py, lifespan() and _proxy().
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from control import admission, guard, tokens

WORKER_URL = os.environ.get("WORKER_URL", "http://127.0.0.1:8000")
# Tokens the worker's KV cache holds. Placeholder until we read the number
# vLLM prints at startup ("GPU KV cache size: ... tokens").
KV_CAPACITY_TOKENS = int(os.environ.get("KV_CAPACITY_TOKENS", "100000"))
TENANT_HEADER = "x-tenant"  # who is asking, for per-tenant budgets


def worker_state() -> admission.WorkerState:
    """Fixed numbers for now (empty cache, nothing waiting); /metrics later."""
    return admission.WorkerState(kv_capacity_tokens=KV_CAPACITY_TOKENS, measured_at=time.time())


@asynccontextmanager
async def lifespan(app: FastAPI):
    # One HTTP client for the whole server, so connections to the worker are reused.
    app.state.client = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=30.0))
    app.state.count_tokens = tokens.load_counter()  # loads the tokenizer once
    app.state.budget = admission.TenantBudget()
    yield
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

    decision = admission.admit(
        worker_state(),
        request.app.state.budget,
        tenant=request.headers.get(TENANT_HEADER, "default"),
        prompt_tokens=request.app.state.count_tokens(payload["messages"]),
        max_tokens=payload["max_tokens"],
    )
    if not decision.ok:
        return reject(decision.status, decision.reason, decision.message, decision.retry_after_s)

    return await forward(request.app.state.client, payload)


async def forward(client: httpx.AsyncClient, payload: dict) -> Response:
    """Send the request to the worker and pass its answer back unchanged."""
    try:
        resp = await client.post(f"{WORKER_URL}/v1/chat/completions", json=payload)
    except httpx.ConnectError:
        return reject(502, "worker_unreachable", f"cannot reach worker at {WORKER_URL}")
    except httpx.TimeoutException:
        return reject(504, "worker_timeout", "worker did not answer in time")
    except httpx.HTTPError as exc:  # e.g. the worker dropped the connection mid-answer
        return reject(502, "worker_error", f"worker request failed: {type(exc).__name__}")
    return Response(
        content=resp.content,
        status_code=resp.status_code,
        media_type=resp.headers.get("content-type"),
    )


def reject(status: int, reason: str, message: str, retry_after_s: int | None = None) -> JSONResponse:
    """OpenAI-style error body; `type` carries our reason code."""
    headers = {"Retry-After": str(retry_after_s)} if retry_after_s is not None else None
    return JSONResponse({"error": {"type": reason, "message": message}}, status_code=status, headers=headers)
