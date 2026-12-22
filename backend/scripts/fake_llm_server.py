"""A fake OpenAI-compatible server for testing the gateway. NOT a model.

    uvicorn scripts.fake_llm_server:app --port 9100

It streams fixed text at a fixed pace, so a load test measures only this
project's own code: admission, connection use and streaming. Numbers obtained
with it say nothing about LLM serving performance. Pace:
FAKE_TTFT_MS (default 200), FAKE_TOKEN_MS (20), FAKE_TOKENS (100).
"""

from __future__ import annotations

import asyncio
import json
import os

from fastapi import FastAPI
from fastapi.responses import StreamingResponse


TTFT_S = float(os.getenv("FAKE_TTFT_MS", "200")) / 1000
TOKEN_S = float(os.getenv("FAKE_TOKEN_MS", "20")) / 1000
TOKENS = int(os.getenv("FAKE_TOKENS", "100"))

app = FastAPI()


@app.post("/v1/chat/completions", response_model=None)
async def completions(body: dict) -> StreamingResponse | dict:
    usage = {"prompt_tokens": 1, "completion_tokens": TOKENS, "total_tokens": TOKENS + 1}
    model = body.get("model", "fake")
    if not body.get("stream"):
        await asyncio.sleep(TTFT_S + TOKENS * TOKEN_S)
        message = {"role": "assistant", "content": "word " * TOKENS}
        return {"model": model, "choices": [{"message": message, "finish_reason": "stop"}], "usage": usage}

    async def events():
        await asyncio.sleep(TTFT_S)
        for _ in range(TOKENS):
            yield f"data: {json.dumps({'model': model, 'choices': [{'delta': {'content': 'word '}}]})}\n\n"
            await asyncio.sleep(TOKEN_S)
        yield f"data: {json.dumps({'model': model, 'choices': [], 'usage': usage})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")
