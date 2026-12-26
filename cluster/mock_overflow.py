"""A local stand-in for the fallback model (control/overflow.py). No model, no spend.

Answers any OpenAI-style chat request with a fixed reply, naming the model
it was asked for. Set MOCK_OVERFLOW_FAIL=1 to make it answer 503 instead, to
watch the gateway pause overflow after repeated failures. Set
MOCK_OVERFLOW_DELAY_S to slow each answer down.

Run it, then start the gateway with OVERFLOW_BASE_URL=http://127.0.0.1:8100/v1
and OVERFLOW_MODEL=mock-fallback.
"""

import asyncio
import os

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

FAIL = os.environ.get("MOCK_OVERFLOW_FAIL", "") == "1"
DELAY_S = float(os.environ.get("MOCK_OVERFLOW_DELAY_S", "0"))
app = FastAPI(title="Mock fallback model (local only)")
calls = 0  # requests received


@app.post("/v1/chat/completions")
async def chat(request: Request):
    global calls
    calls += 1
    body = await request.json()
    await asyncio.sleep(DELAY_S)
    if FAIL:
        return JSONResponse({"error": {"type": "overloaded", "message": "mock fallback set to fail"}}, 503)
    return {
        "id": f"chatcmpl-mock-overflow-{calls}",
        "object": "chat.completion",
        "created": 0,
        "model": body.get("model", ""),
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Mock fallback received your prompt. No model ran."},
            "finish_reason": "stop",
        }],
        "mock_max_tokens": body.get("max_tokens"),  # what the gateway asked for, to check the cap
    }
