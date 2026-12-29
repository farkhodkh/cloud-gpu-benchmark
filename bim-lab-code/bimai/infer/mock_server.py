"""Локальный OpenAI-совместимый сервер /v1/chat/completions (stream и без) для отладки бенчмарка.

Два движка:
- fake — эмуляция движка с continuous batching (как vLLM/TensorRT-LLM): цикл «шагов декодирования»,
  на каждом шаге все активные последовательности получают по токену; время шага растёт с размером
  батча медленно (декодирование ограничено памятью, а не вычислениями), новые запросы добавляют
  к шагу время prefill; сверх max_num_seqs запросы ждут в очереди;
- hf — настоящая Qwen3-0.6B через HFLocalLLM, по одному запросу за раз (наивный сервер без батчинга).

    python -m bimai.infer.mock_server --backend fake --port 8001
    python -m bimai.infer.bench --url http://127.0.0.1:8001/v1 --model mock --concurrency 1,4,16
"""
from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

ANSWER = ('{"in_scope": true, "building_type": "residential", "floors": 9, "floor_height_m": null, '
          '"length_m": 36, "width_m": 14, "total_area_m2": null, "apartments": null, '
          '"structural_system": "monolithic_frame", "has_basement": null, "city": "Казань", "soil": "loam"}')


class ChatRequest(BaseModel):
    model: str = "mock"
    messages: list[dict[str, Any]]
    max_tokens: int | None = 128
    temperature: float = 0.0
    stream: bool = False
    stream_options: dict[str, Any] | None = None


# ---------------------------------------------------------------- fake: continuous batching
@dataclass
class _Seq:
    prompt_tokens: int
    max_tokens: int
    queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    produced: int = 0
    prefilled: bool = False


class FakeEngine:
    """Время шага = step_base_ms + step_per_seq_ms · batch + prefill_per_tok_ms · (токены новых промптов)."""

    name = "fake-continuous-batching"

    def __init__(self, step_base_ms: float = 15.0, step_per_seq_ms: float = 0.8,
                 prefill_per_tok_ms: float = 0.05, max_num_seqs: int = 16):
        self.step_base = step_base_ms / 1000
        self.step_per_seq = step_per_seq_ms / 1000
        self.prefill_per_tok = prefill_per_tok_ms / 1000
        self.max_num_seqs = max_num_seqs
        self.waiting: list[_Seq] = []
        self.running: list[_Seq] = []
        self._task: asyncio.Task | None = None
        self.tokens = ANSWER.replace(",", ", ").split(" ")      # «токены» — куски готового ответа

    async def _loop(self) -> None:
        while self.waiting or self.running:
            while self.waiting and len(self.running) < self.max_num_seqs:
                self.running.append(self.waiting.pop(0))           # continuous batching: вход между шагами
            new_prompt_tok = sum(s.prompt_tokens for s in self.running if not s.prefilled)
            await asyncio.sleep(self.step_base + self.step_per_seq * len(self.running)
                                + self.prefill_per_tok * new_prompt_tok)
            for s in list(self.running):
                s.prefilled = True
                piece = self.tokens[s.produced % len(self.tokens)] + " "
                s.produced += 1
                s.queue.put_nowait(piece)
                if s.produced >= s.max_tokens:
                    s.queue.put_nowait(None)
                    self.running.remove(s)
        self._task = None

    async def generate(self, messages: list[dict[str, Any]], max_tokens: int):
        prompt_tokens = sum(len(str(m.get("content", ""))) for m in messages) // 3 + 8
        seq = _Seq(prompt_tokens, max_tokens)
        self.waiting.append(seq)
        if self._task is None:
            self._task = asyncio.create_task(self._loop())
        while (piece := await seq.queue.get()) is not None:
            yield piece


# ---------------------------------------------------------------- hf: настоящая модель, без батчинга
class HFEngine:
    name = "hf-sequential"

    def __init__(self, llm=None):
        from bimai.infer.hf_local import HFLocalLLM
        self.llm = llm or HFLocalLLM()
        self.lock = asyncio.Lock()

    async def generate(self, messages: list[dict[str, Any]], max_tokens: int):
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        async with self.lock:                                       # один запрос за раз
            def work() -> None:
                for piece in self.llm.stream(messages, max_tokens=max_tokens):
                    loop.call_soon_threadsafe(q.put_nowait, piece)
                loop.call_soon_threadsafe(q.put_nowait, None)
            th = threading.Thread(target=work, daemon=True)
            th.start()
            while (piece := await q.get()) is not None:
                yield piece

    def count_tokens(self, text: str) -> int:
        """Streamer отдаёт куски текста (≈ слова); для usage считаем настоящие токены."""
        return len(self.llm.tokenizer(text)["input_ids"])


def create_app(engine) -> FastAPI:
    app = FastAPI(title="NormaBIM mock LLM server")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "engine": engine.name}

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": "mock", "object": "model", "owned_by": engine.name}]}

    @app.post("/v1/chat/completions")
    async def chat(req: ChatRequest):
        cid, created = f"chatcmpl-{uuid.uuid4().hex[:12]}", int(time.time())
        max_tokens = req.max_tokens or 128
        prompt_tokens = sum(len(str(m.get("content", ""))) for m in req.messages) // 3 + 8

        def chunk(delta: dict[str, Any], finish: str | None = None, usage: dict | None = None) -> str:
            body: dict[str, Any] = {"id": cid, "object": "chat.completion.chunk", "created": created,
                                    "model": req.model, "choices": [{"index": 0, "delta": delta,
                                                                     "finish_reason": finish}]}
            if usage is not None:
                body["choices"], body["usage"] = [], usage
            return f"data: {json.dumps(body, ensure_ascii=False)}\n\n"

        if req.stream:
            async def sse():
                n, parts = 0, []
                yield chunk({"role": "assistant", "content": ""})
                async for piece in engine.generate(req.messages, max_tokens):
                    n += 1
                    parts.append(piece)
                    yield chunk({"content": piece})
                if hasattr(engine, "count_tokens"):
                    n = engine.count_tokens("".join(parts))
                yield chunk({}, "length" if n >= max_tokens else "stop")
                if (req.stream_options or {}).get("include_usage"):
                    yield chunk({}, usage={"prompt_tokens": prompt_tokens, "completion_tokens": n,
                                           "total_tokens": prompt_tokens + n})
                yield "data: [DONE]\n\n"
            return StreamingResponse(sse(), media_type="text/event-stream")

        parts = [p async for p in engine.generate(req.messages, max_tokens)]
        n_out = engine.count_tokens("".join(parts)) if hasattr(engine, "count_tokens") else len(parts)
        return JSONResponse({
            "id": cid, "object": "chat.completion", "created": created, "model": req.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(parts)},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": n_out,
                      "total_tokens": prompt_tokens + n_out},
        })

    return app


def start_in_thread(app: FastAPI, port: int, host: str = "127.0.0.1"):
    """Запуск uvicorn в фоновом потоке (для лаб и тестов). Возвращает server; server.should_exit=True — стоп."""
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.05)
    return server


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["fake", "hf"], default="fake")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--max-num-seqs", type=int, default=16)
    a = ap.parse_args()
    engine = FakeEngine(max_num_seqs=a.max_num_seqs) if a.backend == "fake" else HFEngine()
    uvicorn.run(create_app(engine), host="127.0.0.1", port=a.port)


if __name__ == "__main__":
    main()
