"""Наблюдаемость сервисов: метрики Prometheus, сквозной request id, структурные логи (JSON-строка на событие).

Три сигнала (three pillars):
- метрики  — числа во времени: запросы, задержки, токены, отказы, очередь заданий → /metrics (Prometheus);
- логи     — события с контекстом; в каждой строке trace_id, по нему собирается путь запроса через сервисы;
- трассы   — дерево вызовов с длительностями (OpenTelemetry). Включается, если установлен пакет
             opentelemetry-instrumentation-fastapi и задан OTEL_EXPORTER_OTLP_ENDPOINT (в курсе не запускалось).

Метки (labels) метрик — только с малым числом значений: шаблон маршрута (/jobs/{job_id}), а не путь
с id задания, иначе число временных рядов растёт без предела (cardinality explosion).
"""
from __future__ import annotations

import contextvars
import json
import logging
import os
import sys
import time
import uuid
from typing import Any

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from starlette.requests import Request
from starlette.responses import Response

_request_id: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="")

# ---------------------------------------------------------------- метрики (общие для всех приложений процесса)
HTTP_REQUESTS = Counter("normabim_http_requests_total", "HTTP-запросы", ["service", "route", "method", "status"])
HTTP_LATENCY = Histogram("normabim_http_request_duration_seconds", "Длительность HTTP-запроса", ["service", "route"],
                         buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30))
LLM_CALLS = Counter("normabim_llm_requests_total", "Вызовы LLM", ["service", "model", "purpose"])
LLM_TOKENS = Counter("normabim_llm_tokens_total", "Токены LLM", ["service", "model", "direction"])
LLM_LATENCY = Histogram("normabim_llm_latency_seconds", "Задержка ответа LLM", ["service", "model"],
                        buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60))
RAG_ANSWERS = Counter("normabim_rag_answers_total", "Ответы RAG по исходу", ["outcome"])  # ok|refusal|ungrounded
RETRIEVAL_TOP = Histogram("normabim_retrieval_top_score", "Оценка лучшего фрагмента (для дрейфа запросов)",
                          buckets=(0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.05, 1, 5, 10, 20, 40))
GUARD = Counter("normabim_guard_decisions_total", "Решения входного фильтра", ["label", "action"])
JOBS = Counter("normabim_jobs_total", "Задания проектирования по итоговому статусу", ["status"])
JOBS_QUEUED = Gauge("normabim_jobs_queued", "Заданий в очереди (метрика для HPA)")
JOBS_RUNNING = Gauge("normabim_jobs_running", "Заданий выполняется")
JOB_SECONDS = Histogram("normabim_job_duration_seconds", "Длительность задания проектирования",
                        buckets=(0.5, 1, 2, 5, 10, 30, 60, 120, 300, 600))


def current_request_id() -> str:
    return _request_id.get()


# ---------------------------------------------------------------- логи
class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        d: dict[str, Any] = {"ts": round(record.created, 3), "level": record.levelname, "logger": record.name,
                             "msg": record.getMessage(), "trace_id": getattr(record, "trace_id", "") or _request_id.get()}
        d.update(getattr(record, "extra_fields", {}))
        return json.dumps(d, ensure_ascii=False)


def setup_logging(level: str | None = None) -> None:
    root = logging.getLogger("normabim")
    if any(isinstance(h.formatter, JsonFormatter) for h in root.handlers):
        return
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(JsonFormatter())
    root.addHandler(h)
    root.setLevel(level or os.environ.get("LOG_LEVEL", "INFO"))
    root.propagate = False


def log_event(logger: logging.Logger, msg: str, **fields: Any) -> None:
    logger.info(msg, extra={"extra_fields": fields})


# ---------------------------------------------------------------- middleware
def metrics_middleware(service: str):
    """ASGI-middleware (через app.middleware("http")): request id, метрики, строка лога на запрос."""
    log = logging.getLogger(f"normabim.{service}")

    async def mw(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        token = _request_id.set(rid)
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
        finally:
            dt = time.perf_counter() - t0
            route = request.scope.get("route")
            path = getattr(route, "path", None) or "unmatched"
            if path != "/metrics":
                HTTP_REQUESTS.labels(service, path, request.method, str(status)).inc()
                HTTP_LATENCY.labels(service, path).observe(dt)
                log_event(log, "request", method=request.method, route=path, status=status, ms=round(dt * 1000, 1))
            _request_id.reset(token)
        response.headers["X-Request-ID"] = rid
        return response

    return mw


def metrics_response() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def setup_tracing(app, service: str) -> bool:
    """OpenTelemetry (необязательно): FastAPIInstrumentor создаёт span на каждый запрос и передаёт контекст
    трассировки (заголовок traceparent) дальше. Без пакетов или без OTEL_EXPORTER_OTLP_ENDPOINT — выключено."""
    if not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return False
    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    except ImportError:
        logging.getLogger("normabim").warning("OTEL_EXPORTER_OTLP_ENDPOINT задан, но opentelemetry не установлен")
        return False
    FastAPIInstrumentor.instrument_app(app)
    return True


class MeteredLLM:
    """Обёртка над любым LLMClient: считает вызовы, токены и задержку в метриках Prometheus."""

    def __init__(self, inner, service: str, purpose: str = "chat"):
        self.inner, self.service, self.purpose = inner, service, purpose
        self.model = getattr(inner, "model", "unknown")

    def chat(self, messages, **kw):
        res = self.inner.chat(messages, **kw)
        LLM_CALLS.labels(self.service, self.model, self.purpose).inc()
        LLM_TOKENS.labels(self.service, self.model, "input").inc(res.input_tokens)
        LLM_TOKENS.labels(self.service, self.model, "output").inc(res.output_tokens)
        LLM_LATENCY.labels(self.service, self.model).observe(res.latency_s)
        return res
