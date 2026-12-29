"""Фабрика приложений NormaBIM. Один образ — несколько сервисов: состав роутеров задаёт SERVICES.

    SERVICES=all       uvicorn bimai.services.app:app --port 8000      # всё в одном процессе (ноутбук)
    SERVICES=retrieval uvicorn bimai.services.app:app --port 8001      # отдельные сервисы (compose, k8s)
    SERVICES=parser    uvicorn bimai.services.app:app --port 8002
    SERVICES=design RETRIEVAL_URL=http://retrieval:8001 uvicorn bimai.services.app:app --port 8003
                       uvicorn bimai.services.gateway:app --port 8080  # единая точка входа

Служебные эндпоинты каждого сервиса:
    GET /healthz — liveness: процесс жив (Kubernetes перезапустит контейнер, если нет);
    GET /readyz  — readiness: ресурсы загружены, можно слать трафик (иначе 503 и под выводится из Service);
    GET /metrics — метрики Prometheus;  GET /docs — OpenAPI (Swagger UI).
"""
from __future__ import annotations

import logging
import threading
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from bimai.interfaces import LLMClient, Retriever

from .config import Settings
from .observability import MeteredLLM, metrics_middleware, metrics_response, setup_logging, setup_tracing

VERSION = "1.0.0"
log = logging.getLogger("normabim.app")


class Resources:
    """Тяжёлые объекты процесса. Загружаются в фоне при старте: /healthz отвечает сразу, /readyz — после загрузки."""

    def __init__(self, settings: Settings, *, retriever: Retriever | None = None, llm: LLMClient | None = None):
        self.settings = settings
        self.retriever, self.llm = retriever, llm
        self.retriever_kind = "injected" if retriever is not None else ""
        self.jobs = None
        self.ready = False
        self.error = ""
        self.load_seconds = 0.0

    def load(self, retries: int = 5, delay_s: float = 3.0) -> None:
        """Загрузка с повторами: в compose/k8s соседние сервисы (Qdrant) могут подняться позже нас."""
        from .llm_backend import make_llm
        from .resources import retriever_for

        t0 = time.perf_counter()
        for attempt in range(1, retries + 1):
            try:
                need_retriever = bool({"retrieval", "design"} & set(self.settings.services))
                if self.retriever is None and need_retriever:
                    self.retriever, self.retriever_kind = retriever_for(self.settings)
                if self.llm is None:
                    self.llm = make_llm(self.settings)
                if "design" in self.settings.services and self.jobs is None:
                    from .design_api import JobStore
                    self.jobs = JobStore(self.settings.jobs_dir, self.settings.design_workers)
                self.ready, self.error = True, ""
                break
            except Exception as e:  # noqa: BLE001 — показываем причину в /readyz, процесс не роняем
                self.error = f"попытка {attempt}/{retries}: {type(e).__name__}: {e}"
                log.warning("ресурсы не загрузились: %s", self.error)
                time.sleep(delay_s if attempt < retries else 0)
        self.load_seconds = round(time.perf_counter() - t0, 2)

    def llm_metered(self, purpose: str) -> LLMClient | None:
        return MeteredLLM(self.llm, self.settings.service_name, purpose) if self.llm is not None else None


def create_app(settings: Settings | None = None, *, retriever: Retriever | None = None,
               llm: LLMClient | None = None, background_load: bool = True) -> FastAPI:
    settings = settings or Settings.from_env()
    setup_logging()
    res = Resources(settings, retriever=retriever, llm=llm)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if background_load:
            threading.Thread(target=res.load, daemon=True, name="load-resources").start()
        else:
            res.load()
        yield
        if res.jobs is not None:
            res.jobs.shutdown()

    app = FastAPI(title=f"NormaBIM ({', '.join(settings.services)})", version=VERSION, lifespan=lifespan)
    app.state.resources = res
    app.middleware("http")(metrics_middleware(settings.service_name))
    setup_tracing(app, settings.service_name)

    if "retrieval" in settings.services:
        from .retrieval_api import router as r1
        app.include_router(r1)
    if "parser" in settings.services:
        from .parser_api import router as r2
        app.include_router(r2)
    if "design" in settings.services:
        from .design_api import router as r3
        app.include_router(r3)

    @app.get("/healthz", tags=["ops"])
    async def healthz() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/readyz", tags=["ops"])
    async def readyz() -> JSONResponse:
        body: dict[str, Any] = {"ready": res.ready, "retriever": res.retriever_kind,
                                "llm": getattr(res.llm, "model", None), "load_seconds": res.load_seconds,
                                "config": settings.public(), "version": VERSION}
        if res.error:
            body["error"] = res.error
        return JSONResponse(body, status_code=200 if res.ready else 503)

    @app.get("/metrics", tags=["ops"], include_in_schema=False)
    async def metrics():
        return metrics_response()

    return app


def __getattr__(name: str):
    # `uvicorn bimai.services.app:app` — приложение создаётся при первом обращении, а не при импорте модуля
    # (импорт в тестах не читает окружение и не поднимает индекс)
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
