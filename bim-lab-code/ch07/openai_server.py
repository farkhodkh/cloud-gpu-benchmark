# ch07/openai_server.py
"""Учебный OpenAI-совместимый сервер: POST /v1/chat/completions и GET /v1/models поверх Qwen3-0.6B.

Это не замена vLLM (нет батчинга, PagedAttention, constrained decoding на сервере), а «макет» протокола:
клиент OpenAICompatClient не отличает его от vLLM, SGLang, trtllm-serve, Ollama, llama-server или NIM.

    python ch07/openai_server.py --port 8007
    curl http://127.0.0.1:8007/v1/models
"""
import argparse
import json
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import uvicorn  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.responses import StreamingResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from bimai.llm import HFLocalClient  # noqa: E402

MODEL = "Qwen/Qwen3-0.6B"
app = FastAPI(title="NormaBIM mock OpenAI server")
llm = None


class ChatRequest(BaseModel):
    model: str = MODEL
    messages: list[dict]
    temperature: float = 0.0
    max_tokens: int = 512
    tools: list[dict] | None = None
    response_format: dict | None = None
    stream: bool = False


@app.on_event("startup")
def load() -> None:
    global llm
    llm = HFLocalClient(MODEL)


@app.get("/v1/models")
def models() -> dict:
    return {"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "local"}]}


def _messages(req: ChatRequest) -> list[dict]:
    msgs = [dict(m) for m in req.messages]
    rf = req.response_format or {}
    if rf.get("type") == "json_schema":                      # без constrained decoding: схема уходит в промпт
        hint = "Ответь только JSON по схеме: " + json.dumps(rf["json_schema"]["schema"], ensure_ascii=False)
        msgs.insert(0, {"role": "system", "content": hint})
    return msgs


@app.post("/v1/chat/completions")
def chat(req: ChatRequest):
    cid, created = f"chatcmpl-{uuid.uuid4().hex[:12]}", int(time.time())
    msgs = _messages(req)
    if req.stream:
        def events():
            for piece in llm.stream(msgs, temperature=req.temperature, max_tokens=req.max_tokens):
                chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL,
                         "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            end = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL,
                   "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            yield f"data: {json.dumps(end)}\n\ndata: [DONE]\n\n"
        return StreamingResponse(events(), media_type="text/event-stream")
    res = llm.chat(msgs, tools=req.tools, temperature=req.temperature, max_tokens=req.max_tokens)
    message: dict = {"role": "assistant", "content": res.text or None}
    if res.tool_calls:
        message["tool_calls"] = [{"id": c["id"], "type": "function", "function": {
            "name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}} for c in res.tool_calls]
    return {"id": cid, "object": "chat.completion", "created": created, "model": MODEL,
            "choices": [{"index": 0, "message": message,
                         "finish_reason": "tool_calls" if res.tool_calls else "stop"}],
            "usage": {"prompt_tokens": res.input_tokens, "completion_tokens": res.output_tokens,
                      "total_tokens": res.input_tokens + res.output_tokens}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8007)
    a = ap.parse_args()
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
