"""A local stand-in for vLLM. No GPU or model.

/metrics reports the three gauges the gateway reads, in vLLM's format:
running = requests being answered now, waiting = 0, KV usage = 1% per
running request. Set MOCK_DELAY_S to make each answer take that long, so
requests overlap and the gateway's routing shows up in a live run.

Cold start, for warmup: the first MOCK_COLD_REQUESTS requests after the
worker starts each wait MOCK_COLD_S more (default 0.5 s) before answering.
`stream: true` answers as server-sent events, like vLLM, so warmup can time
the first chunk.
"""

import asyncio
import json
import os
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

MODEL = "texttinyllama"
DELAY_S = float(os.environ.get("MOCK_DELAY_S", "0"))
COLD_REQUESTS = int(os.environ.get("MOCK_COLD_REQUESTS", "0"))
COLD_S = float(os.environ.get("MOCK_COLD_S", "0.5"))
ANSWER = "Mock worker received your prompt. No model ran."
app = FastAPI(title="Mock vLLM worker (local only)")
running = 0  # requests being answered right now
served = 0   # requests started since the worker came up


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    model: Literal["texttinyllama"]
    messages: list[Message] = Field(min_length=1)
    stream: bool = False


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": MODEL, "object": "model", "created": 0, "owned_by": "mock"}]}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    labels = f'{{engine="0",model_name="{MODEL}"}}'
    return (
        f"vllm:num_requests_running{labels} {running}\n"
        f"vllm:num_requests_waiting{labels} 0\n"
        f"vllm:kv_cache_usage_perc{labels} {min(1.0, running * 0.01)}\n"
    )


def delay_s() -> float:
    """This request's wait: MOCK_DELAY_S, plus MOCK_COLD_S while still cold."""
    global served
    served += 1
    return DELAY_S + (COLD_S if served <= COLD_REQUESTS else 0.0)


def chunk(model: str, delta: dict, finish: str | None = None) -> str:
    body = {"id": "chatcmpl-local-mock", "object": "chat.completion.chunk", "created": 0, "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return f"data: {json.dumps(body)}\n\n"


async def stream(model: str, wait_s: float):
    global running
    running += 1
    try:
        await asyncio.sleep(wait_s)  # time to first token
        yield chunk(model, {"role": "assistant", "content": ""})
        yield chunk(model, {"content": ANSWER})
        yield chunk(model, {}, "stop")
        yield "data: [DONE]\n\n"
    finally:
        running -= 1


@app.post("/v1/chat/completions")
async def chat(payload: ChatRequest):
    global running
    wait_s = delay_s()
    if payload.stream:
        return StreamingResponse(stream(payload.model, wait_s), media_type="text/event-stream")
    running += 1
    try:
        await asyncio.sleep(wait_s)
    finally:
        running -= 1
    return {
        "id": "chatcmpl-local-mock",
        "object": "chat.completion",
        "created": 0,
        "model": payload.model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": ANSWER},
            "finish_reason": "stop",
        }],
    }
