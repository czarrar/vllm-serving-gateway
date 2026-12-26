"""A local stand-in for vLLM. No GPU, model, or streaming.

/metrics reports the three gauges the gateway reads, in vLLM's format:
running = requests being answered now, waiting = 0, KV usage = 1% per
running request. Set MOCK_DELAY_S to make each answer take that long, so
requests overlap and the gateway's routing shows up in a live run.
"""

import asyncio
import os
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

MODEL = "texttinyllama"
DELAY_S = float(os.environ.get("MOCK_DELAY_S", "0"))
app = FastAPI(title="Mock vLLM worker (local only)")
running = 0  # requests being answered right now


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    model: Literal["texttinyllama"]
    messages: list[Message] = Field(min_length=1)
    stream: Literal[False] = False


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


@app.post("/v1/chat/completions")
async def chat(payload: ChatRequest):
    global running
    running += 1
    try:
        await asyncio.sleep(DELAY_S)
    finally:
        running -= 1
    return {
        "id": "chatcmpl-local-mock",
        "object": "chat.completion",
        "created": 0,
        "model": payload.model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Mock worker received your prompt. No model ran."},
            "finish_reason": "stop",
        }],
    }
