"""FastAPI-шлюз перед Triton (гл. 20): продуктовый API для RAG NormaBIM — /rerank и /embed.

Зачем шлюз, если у Triton есть HTTP/gRPC? Протокол KServe v2 — низкоуровневый: тензоры, типы, формы.
Продукту (retrieval-сервис гл. 14, конвейер гл. 16) нужен контракт предметной области: «вопрос + пункты →
отсортированные пункты». Шлюз:
- проверяет вход (pydantic), ограничивает размер (не больше 64 пунктов — max_batch_size модели);
- превращает JSON в тензоры BYTES и обратно, добавляет префиксы e5 («query: » / «passage: »);
- выбирает модель (rerank — ONNX Runtime на CPU, rerank_trt — TensorRT на GPU) — клиенты не меняются;
- отдаёт свои метрики (задержка шлюза и Triton отдельно) и пробрасывает здоровье Triton в /readyz.

    TRITON_URL=localhost:8000 uvicorn app:app --port 8090        (из папки triton-server/gateway)
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal

import numpy as np
import tritonclient.http.aio as tc
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

TRITON_URL = os.getenv("TRITON_URL", "localhost:8000")
RERANK_MODEL = os.getenv("RERANK_MODEL", "rerank")          # rerank_trt на GPU
EMBED_MODEL = os.getenv("EMBED_MODEL", "embed_e5")
MAX_ITEMS = 64

REQS = Counter("gateway_requests_total", "Запросы шлюза", ["route", "status"])
LAT = Histogram("gateway_request_seconds", "Полная задержка запроса шлюза", ["route"],
                buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5))
TRITON_LAT = Histogram("gateway_triton_seconds", "Задержка вызова Triton из шлюза", ["model"],
                       buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5))
ITEMS = Histogram("gateway_items_per_request", "Пунктов/текстов в запросе", ["route"],
                  buckets=(1, 2, 5, 10, 20, 32, 48, 64))

log = logging.getLogger("normabim.gateway")
_h = logging.StreamHandler(sys.stdout)
_h.setFormatter(logging.Formatter("%(message)s"))
log.addHandler(_h)
log.setLevel(logging.INFO)


class RerankIn(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    passages: list[str] = Field(min_length=1, max_length=MAX_ITEMS)
    top_k: int | None = Field(default=None, ge=1, le=MAX_ITEMS)


class RerankItem(BaseModel):
    index: int
    score: float


class RerankOut(BaseModel):
    model: str
    results: list[RerankItem]
    triton_ms: float


class EmbedIn(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=MAX_ITEMS)
    kind: Literal["query", "passage"] = "query"


class EmbedOut(BaseModel):
    model: str
    dim: int
    embeddings: list[list[float]]
    triton_ms: float


def _bytes_input(name: str, items: list[str]) -> tc.InferInput:
    """Строки → тензор BYTES формы [B, 1] (ось 0 — батч, как в config.pbtxt: max_batch_size + dims [1])."""
    arr = np.array([s.encode("utf-8") for s in items], dtype=object).reshape(-1, 1)
    inp = tc.InferInput(name, list(arr.shape), "BYTES")
    inp.set_data_from_numpy(arr)
    return inp


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.triton = tc.InferenceServerClient(url=TRITON_URL)
    yield
    await app.state.triton.close()


app = FastAPI(title="NormaBIM rerank/embed gateway", version="0.1", lifespan=lifespan)


@app.middleware("http")
async def observe(request: Request, call_next):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    status = 500
    try:
        resp = await call_next(request)
        status = resp.status_code
        resp.headers["x-request-id"] = rid
        return resp
    finally:
        route = request.url.path
        if route in ("/rerank", "/embed"):
            dt = time.perf_counter() - t0
            REQS.labels(route, str(status)).inc()
            LAT.labels(route).observe(dt)
            log.info(json.dumps({"ts": round(time.time(), 3), "trace_id": rid, "route": route, "status": status,
                                 "ms": round(dt * 1000, 1)}, ensure_ascii=False))


async def _infer(model: str, inputs: list[tc.InferInput], output: str) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    try:
        res = await app.state.triton.infer(model, inputs, outputs=[tc.InferRequestedOutput(output)])
    except Exception as e:                                # noqa: BLE001 — Triton недоступен / модель не готова
        raise HTTPException(503, f"Triton: {e}") from e
    dt = time.perf_counter() - t0
    TRITON_LAT.labels(model).observe(dt)
    return res.as_numpy(output), dt * 1000


@app.post("/rerank", response_model=RerankOut)
async def rerank(body: RerankIn) -> RerankOut:
    n = len(body.passages)
    ITEMS.labels("/rerank").observe(n)
    scores, ms = await _infer(RERANK_MODEL, [_bytes_input("QUERY", [body.query] * n),
                                             _bytes_input("DOC", body.passages)], "SCORE")
    s = scores.reshape(-1)
    order = np.argsort(-s, kind="stable")[: body.top_k or n]
    return RerankOut(model=RERANK_MODEL, results=[RerankItem(index=int(i), score=float(s[i])) for i in order],
                     triton_ms=round(ms, 2))


@app.post("/embed", response_model=EmbedOut)
async def embed(body: EmbedIn) -> EmbedOut:
    ITEMS.labels("/embed").observe(len(body.texts))
    prefix = "query: " if body.kind == "query" else "passage: "
    vecs, ms = await _infer(EMBED_MODEL, [_bytes_input("TEXT", [prefix + t for t in body.texts])], "EMBEDDING")
    return EmbedOut(model=EMBED_MODEL, dim=int(vecs.shape[1]), embeddings=vecs.round(6).tolist(),
                    triton_ms=round(ms, 2))


@app.get("/healthz")
async def healthz():
    """Живость: процесс шлюза отвечает и Triton жив (liveness). Kubernetes перезапустит под, если нет."""
    try:
        live = await app.state.triton.is_server_live()
    except Exception:                                     # noqa: BLE001
        live = False
    return {"gateway": "ok", "triton_live": live}


@app.get("/readyz")
async def readyz():
    """Готовность: Triton готов и ОБЕ модели загружены (readiness). Иначе 503 — балансировщик не шлёт трафик."""
    try:
        t = app.state.triton
        models = {m: await t.is_model_ready(m) for m in (RERANK_MODEL, EMBED_MODEL)}
        ready = await t.is_server_ready() and all(models.values())
    except Exception as e:                                # noqa: BLE001
        raise HTTPException(503, f"Triton недоступен: {e}") from e
    if not ready:
        raise HTTPException(503, {"models": models})
    return {"ready": True, "models": models}


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
