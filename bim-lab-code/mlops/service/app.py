"""Сервис намерений NormaBIM: токенизация → Triton (или ONNX Runtime) → маршрут запроса + метрики, дрейф, трассы.

    POST /classify  {"text": "..."}                    → intent, confidence, handler, model_version, route
    POST /feedback  {"request_id": "...", "true_intent": "..."}   → отложенная метка (для онлайн-точности)
    GET  /healthz /readyz /version /metrics

Каталог SERVING_DIR (его пишет mlops/deploy.py, сервис только читает):
    routing.json           {"stable": "1", "canary": "2" | null, "canary_weight": 0.1}
    bundles/<версия>/      tokenizer.json, tokenizer_config.json, serving.json, drift_reference.json
                           (+ model.onnx — только для BACKEND=ort)
routing.json перечитывается при изменении: выкатка и откат не требуют перезапуска сервиса.

Переменные: BACKEND=triton|ort, SERVING_DIR, TRITON_URL, TRITON_MODEL, ROUTER_THRESHOLD (0.9 — порог из
мини-проекта гл. 19), OTEL_EXPORTER_OTLP_ENDPOINT (включает трассы), LOG_LEVEL.
"""
from __future__ import annotations

import json
import logging
import os
import random
import sys
import time
import uuid
from collections import OrderedDict
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field
from starlette.responses import Response

try:                                   # в образе сервиса mlops/ лежит рядом; в репозитории — пакет mlops
    from mlops.drift import ONLINE_FEATURES, OnlineDrift
except ImportError:  # pragma: no cover
    from drift import ONLINE_FEATURES, OnlineDrift

HANDLERS = {"norms_question": "rag", "documentation_request": "doc_sections", "design_request": "design_pipeline",
            "load_calculation": "loads_agent", "estimate_request": "estimator_agent", "out_of_scope": "refuse"}
SERVICE = "normabim-intent"


# ---------------------------------------------------------------- логи: JSON-строка, в ней trace_id
class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        d = {"ts": round(record.created, 3), "level": record.levelname, "msg": record.getMessage(),
             "service": SERVICE, **getattr(record, "fields", {})}
        try:
            from opentelemetry import trace
            ctx = trace.get_current_span().get_span_context()
            if ctx.is_valid:
                d["trace_id"], d["span_id"] = f"{ctx.trace_id:032x}", f"{ctx.span_id:016x}"
        except ImportError:  # pragma: no cover
            pass
        return json.dumps(d, ensure_ascii=False)


log = logging.getLogger(SERVICE)
if not log.handlers:
    _h = logging.StreamHandler(sys.stdout)
    _h.setFormatter(JsonFormatter())
    log.addHandler(_h)
    log.setLevel(os.environ.get("LOG_LEVEL", "INFO"))
    log.propagate = False


# ---------------------------------------------------------------- метрики (свой реестр: несколько app в тестах)
class Metrics:
    def __init__(self) -> None:
        r = self.registry = CollectorRegistry()
        self.requests = Counter("intent_requests_total", "Классифицированные запросы",
                                ["model_version", "route", "intent"], registry=r)
        self.latency = Histogram("intent_request_seconds", "Длительность /classify", ["route"], registry=r,
                                 buckets=(0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 10))
        self.backend = Histogram("intent_backend_seconds", "Вызов бэкенда (Triton/ORT)", ["backend"], registry=r,
                                 buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 1, 5))
        self.confidence = Histogram("intent_confidence", "Уверенность top-1", ["model_version"], registry=r,
                                    buckets=(0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0))
        self.low_conf = Counter("intent_low_confidence_total", "Ниже порога → LLM-разбор", ["model_version"], registry=r)
        self.chars = Histogram("intent_input_chars", "Длина запроса, символов", registry=r,
                               buckets=(10, 20, 40, 60, 80, 120, 160, 240, 400))
        self.psi = Gauge("intent_input_drift_psi", "PSI признака запросов к эталону (окно последних N)", ["feature"],
                         registry=r)
        self.feedback = Counter("intent_feedback_total", "Отложенные метки", ["model_version", "outcome"], registry=r)
        self.errors = Counter("intent_errors_total", "Ошибки", ["kind"], registry=r)
        self.weight = Gauge("intent_routing_weight", "Доля трафика на версию", ["model_version"], registry=r)


# ---------------------------------------------------------------- пакет версии: токенизатор + контракт
class Bundle:
    def __init__(self, d: Path):
        from tokenizers import Tokenizer

        self.dir = d
        self.cfg = json.loads((d / "serving.json").read_text(encoding="utf-8"))
        tcfg = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))
        pad = tcfg.get("pad_token", "[PAD]")
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tok.enable_truncation(max_length=self.cfg["max_length"])   # max_length — свойство ВЕРСИИ модели
        self.tok.enable_padding(pad_id=self.tok.token_to_id(pad), pad_token=pad)
        self.labels: list[str] = self.cfg["labels"]
        self._ort = None

    def encode(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        enc = self.tok.encode_batch(texts)
        return (np.array([e.ids for e in enc], dtype=np.int64), np.array([e.attention_mask for e in enc], dtype=np.int64))

    def ort(self):
        if self._ort is None:
            import onnxruntime as ort
            self._ort = ort.InferenceSession(str(self.dir / "model.onnx"), providers=["CPUExecutionProvider"])
        return self._ort


class Routing:
    def __init__(self, path: Path):
        self.path, self.mtime, self.data = path, -1.0, {"stable": "1", "canary": None, "canary_weight": 0.0}

    def get(self) -> dict:
        try:
            m = self.path.stat().st_mtime
            if m != self.mtime:
                self.data, self.mtime = json.loads(self.path.read_text(encoding="utf-8")), m
        except FileNotFoundError:
            pass
        return self.data

    def choose(self) -> tuple[str, str]:
        d = self.get()
        if d.get("canary") and random.random() < float(d.get("canary_weight", 0)):
            return str(d["canary"]), "canary"
        return str(d["stable"]), "stable"


class ClassifyIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    request_id: str | None = None


class FeedbackIn(BaseModel):
    request_id: str
    true_intent: str


def setup_tracing(app: FastAPI) -> None:
    """OpenTelemetry: спаны HTTP-запросов (инструментация FastAPI) + ручные спаны tokenize / backend.infer.
    Экспорт OTLP/HTTP в OpenTelemetry Collector (OTEL_EXPORTER_OTLP_ENDPOINT, например http://otel-collector:4318)."""
    if not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return
    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": SERVICE,
                                                        "service.version": os.environ.get("IMAGE_TAG", "dev")}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))   # endpoint берётся из переменной окружения
    trace.set_tracer_provider(provider)
    FastAPIInstrumentor.instrument_app(app, excluded_urls="metrics,healthz,readyz")


def create_app(serving_dir: str | Path | None = None, backend: str | None = None) -> FastAPI:
    serving = Path(serving_dir or os.environ.get("SERVING_DIR", "/serving"))
    backend = backend or os.environ.get("BACKEND", "triton")
    triton_url = os.environ.get("TRITON_URL", "http://triton:8000").rstrip("/")
    triton_model = os.environ.get("TRITON_MODEL", "intent_classifier")
    threshold = float(os.environ.get("ROUTER_THRESHOLD", "0.9"))
    m = Metrics()
    routing = Routing(serving / "routing.json")
    bundles: dict[str, Bundle] = {}
    recent: OrderedDict[str, tuple[str, str]] = OrderedDict()    # request_id → (версия, предсказание), LRU
    drift: OnlineDrift | None = None
    n_seen = 0
    app = FastAPI(title="NormaBIM intent service", version="22.0")
    setup_tracing(app)

    try:
        from opentelemetry import trace
        tracer = trace.get_tracer(SERVICE)
    except ImportError:  # pragma: no cover
        tracer = None

    def span(name: str, **attrs):
        if tracer is None:
            from contextlib import nullcontext
            return nullcontext()
        return tracer.start_as_current_span(name, attributes=attrs)

    def bundle(version: str) -> Bundle:
        if version not in bundles:
            bundles[version] = Bundle(serving / "bundles" / version)
        return bundles[version]

    async def infer(version: str, ids: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, str]:
        t0 = time.perf_counter()
        try:
            if backend == "ort":
                out = bundle(version).ort().run(["logits"], {"input_ids": ids, "attention_mask": mask})[0]
                return out, version
            import httpx
            body = {"inputs": [{"name": "input_ids", "shape": list(ids.shape), "datatype": "INT64", "data": ids.ravel().tolist()},
                               {"name": "attention_mask", "shape": list(mask.shape), "datatype": "INT64",
                                "data": mask.ravel().tolist()}],
                    "outputs": [{"name": "logits"}]}
            async with httpx.AsyncClient(timeout=10) as c:
                r = await c.post(f"{triton_url}/v2/models/{triton_model}/versions/{version}/infer", json=body)
            if r.status_code != 200:
                m.errors.labels("triton").inc()
                raise HTTPException(503, f"triton {r.status_code}: {r.text[:200]}")
            o = r.json()
            out = np.array(o["outputs"][0]["data"], dtype=np.float32).reshape(o["outputs"][0]["shape"])
            return out, str(o.get("model_version", version))
        finally:
            m.backend.labels(backend).observe(time.perf_counter() - t0)

    @app.post("/classify")
    async def classify(inp: ClassifyIn, request: Request):
        nonlocal drift, n_seen
        t0 = time.perf_counter()
        rid = inp.request_id or request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        version, route = routing.choose()
        b = bundle(version)
        with span("tokenize", max_length=b.cfg["max_length"]):
            ids, mask = b.encode([inp.text])
        with span("backend.infer", backend=backend, model_version=version, seq_len=int(ids.shape[1])):
            logits, served = await infer(version, ids, mask)
        z = logits[0] - logits[0].max()
        p = np.exp(z) / np.exp(z).sum()
        k = int(p.argmax())
        intent, conf = b.labels[k], float(p[k])
        low = conf < threshold
        # метрики и дрейф
        m.requests.labels(served, route, intent).inc()
        m.confidence.labels(served).observe(conf)
        if low:
            m.low_conf.labels(served).inc()
        m.chars.observe(len(inp.text))
        if drift is None and (b.dir / "drift_reference.json").exists():
            drift = OnlineDrift.from_file(b.dir / "drift_reference.json",
                                          window=int(os.environ.get("DRIFT_WINDOW", "200")))
        if drift is not None:
            drift.add(inp.text)
            n_seen += 1
            if n_seen % 10 == 0:
                for f, v in drift.psi().items():
                    if v == v:                    # не NaN: окно набрано
                        m.psi.labels(f).set(v)
        recent[rid] = (served, intent)
        if len(recent) > 10_000:
            recent.popitem(last=False)
        dt = time.perf_counter() - t0
        m.latency.labels(route).observe(dt)
        log.info("classified", extra={"fields": {"request_id": rid, "intent": intent, "confidence": round(conf, 4),
                                                 "model_version": served, "route": route, "ms": round(dt * 1000, 2)}})
        return {"request_id": rid, "intent": intent, "confidence": round(conf, 4), "model_version": served,
                "route": route, "handler": "llm_classify" if low else HANDLERS[intent], "use_llm_fallback": low}

    @app.post("/feedback")
    async def feedback(inp: FeedbackIn):
        if inp.true_intent not in HANDLERS:
            raise HTTPException(422, f"неизвестное намерение {inp.true_intent!r}")
        hit = recent.get(inp.request_id)
        if hit is None:
            m.errors.labels("feedback_unknown_request").inc()
            raise HTTPException(404, "request_id не найден (устарел или не было)")
        version, pred = hit
        outcome = "correct" if pred == inp.true_intent else "wrong"
        m.feedback.labels(version, outcome).inc()
        return {"request_id": inp.request_id, "model_version": version, "outcome": outcome}

    @app.get("/healthz")
    async def healthz():
        return {"ok": True}

    @app.get("/readyz")
    async def readyz():
        d = routing.get()
        versions = [str(d["stable"])] + ([str(d["canary"])] if d.get("canary") else [])
        if backend == "ort":
            return {"ready": True, "versions": versions}
        import httpx
        async with httpx.AsyncClient(timeout=3) as c:
            for v in versions:
                try:
                    r = await c.get(f"{triton_url}/v2/models/{triton_model}/versions/{v}/ready")
                except httpx.HTTPError as e:
                    raise HTTPException(503, f"triton недоступен: {e}") from e
                if r.status_code != 200:
                    raise HTTPException(503, f"версия {v} не готова в Triton")
        return {"ready": True, "versions": versions}

    @app.get("/version")
    async def version_info():
        d = routing.get()
        return {"routing": d, "backend": backend,
                "max_length": {v: bundle(v).cfg["max_length"] for v in [str(d["stable"])] + ([str(d["canary"])] if d.get("canary") else [])}}

    @app.get("/metrics")
    async def metrics():
        d = routing.get()
        m.weight.clear()
        cw = float(d.get("canary_weight", 0)) if d.get("canary") else 0.0
        m.weight.labels(str(d["stable"])).set(1 - cw)
        if d.get("canary"):
            m.weight.labels(str(d["canary"])).set(cw)
        return Response(generate_latest(m.registry), media_type=CONTENT_TYPE_LATEST)

    app.state.metrics = m
    app.state.features = ONLINE_FEATURES
    return app


app = create_app() if os.environ.get("SERVING_DIR") else None    # uvicorn mlops.service.app:app (в контейнере)
