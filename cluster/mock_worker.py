"""A local stand-in for vLLM. No GPU or model.

/metrics reports the three gauges the gateway reads, in vLLM's format:
running = requests being answered now, waiting = 0, KV usage = 1% per
running request. Set MOCK_DELAY_S to make each answer take that long, so
requests overlap and the gateway's routing shows up in a live run.

Cold start, for warmup: the first MOCK_COLD_REQUESTS requests after the
worker starts each wait MOCK_COLD_S more (default 0.5 s) before answering.
`stream: true` answers as server-sent events, like vLLM, so warmup can time
the first chunk.

For the ramp: /metrics also has vLLM's time-to-first-token histogram
(vllm:time_to_first_token_seconds, same buckets as vLLM 0.13), recording each
request's wait. MOCK_LOAD_S adds that many seconds to a request's wait for
each request already running, so the wait grows with load, as on a busy GPU.
"""

import asyncio
import bisect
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
LOAD_S = float(os.environ.get("MOCK_LOAD_S", "0"))
# vLLM 0.13's buckets for vllm:time_to_first_token_seconds (v1/metrics/loggers.py)
TTFT_BUCKETS = [0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0,
                2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0, 160.0, 640.0, 2560.0]
ANSWER = "Mock worker received your prompt. No model ran."
app = FastAPI(title="Mock vLLM worker (local only)")
running = 0  # requests being answered right now
served = 0   # requests started since the worker came up
ttft_counts = [0] * (len(TTFT_BUCKETS) + 1)  # per bucket, not cumulative; last is +Inf
ttft_sum = 0.0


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
        + histogram()
    )


def histogram() -> str:
    name = "vllm:time_to_first_token_seconds"
    lines, total = [], 0
    for le, n in zip([*map(str, TTFT_BUCKETS), "+Inf"], ttft_counts):
        total += n
        lines.append(f'{name}_bucket{{engine="0",le="{le}",model_name="{MODEL}"}} {total}')
    lines += [f'{name}_count{{engine="0",model_name="{MODEL}"}} {total}',
              f'{name}_sum{{engine="0",model_name="{MODEL}"}} {ttft_sum}']
    return "\n".join(lines) + "\n"


def observe(seconds: float) -> None:
    """Count one first token, as vLLM does when the first token is out."""
    global ttft_sum
    ttft_sum += seconds
    ttft_counts[bisect.bisect_left(TTFT_BUCKETS, seconds)] += 1


def delay_s() -> float:
    """This request's wait: MOCK_DELAY_S, plus MOCK_COLD_S while still cold,
    plus MOCK_LOAD_S for each request already running."""
    global served
    served += 1
    return DELAY_S + (COLD_S if served <= COLD_REQUESTS else 0.0) + LOAD_S * running


def chunk(model: str, delta: dict, finish: str | None = None) -> str:
    body = {"id": "chatcmpl-local-mock", "object": "chat.completion.chunk", "created": 0, "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return f"data: {json.dumps(body)}\n\n"


async def stream(model: str, wait_s: float):
    global running
    running += 1
    try:
        await asyncio.sleep(wait_s)  # time to first token
        observe(wait_s)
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
        observe(wait_s)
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
