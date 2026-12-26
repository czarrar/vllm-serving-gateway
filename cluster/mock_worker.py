"""A local stand-in for vLLM. No GPU, model, or streaming."""

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL = "texttinyllama"
app = FastAPI(title="Mock vLLM worker (local only)")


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


@app.post("/v1/chat/completions")
def chat(payload: ChatRequest):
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
