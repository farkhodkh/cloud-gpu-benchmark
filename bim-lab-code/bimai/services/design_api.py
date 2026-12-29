"""design-сервис: асинхронные задания проектирования.

    POST /jobs            → 202 {job_id, status: queued}     — сразу, не дожидаясь расчёта
    GET  /jobs/{job_id}   → статус, этап, вопросы, ключевые числа, список файлов
    GET  /jobs/{job_id}/files/{name} → артефакт (план SVG, смета, пояснительная записка, пакет JSON)

Почему не синхронный POST /design: с настоящей LLM прогон идёт минуты, а HTTP-клиенты, балансировщики
и ingress обрывают запросы через 30–60 с. Задание кладётся в очередь, клиент опрашивает статус (polling).
Здесь очередь — ThreadPoolExecutor в процессе (просто, но задания теряются при рестарте пода); в продакшене —
брокер (Redis/RabbitMQ/NATS) и отдельные воркеры, а статусы — в БД. Метрика normabim_jobs_queued — вход для HPA.
"""
from __future__ import annotations

import contextvars
import json
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from bimai.evals.guard import classify

from .observability import GUARD, JOB_SECONDS, JOBS, JOBS_QUEUED, JOBS_RUNNING, log_event
from .schemas_api import JobIn, JobOut

router = APIRouter(tags=["design"])
log = logging.getLogger("normabim.design")


class JobStore:
    def __init__(self, jobs_dir: str | Path, workers: int = 2):
        self.dir = Path(jobs_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, dict[str, Any]] = {}
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="design")

    def update(self, job_id: str, **fields: Any) -> None:
        with self.lock:
            self.jobs[job_id].update(fields)
            snap = dict(self.jobs[job_id])
        (self.dir / job_id).mkdir(exist_ok=True)
        (self.dir / job_id / "job.json").write_text(json.dumps(snap, ensure_ascii=False, default=str), "utf-8")

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self.lock:
            j = self.jobs.get(job_id)
            return dict(j) if j else None

    def shutdown(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)


def _work(resources, job_id: str, text: str, spec_mode: str | None) -> None:
    from bimai.pipeline import run

    store: JobStore = resources.jobs
    JOBS_QUEUED.dec()
    JOBS_RUNNING.inc()
    store.update(job_id, status="running", stage="parse")
    t0 = time.perf_counter()
    try:
        res = run(text, llm=resources.llm_metered("design"), retriever=resources.retriever,
                  out_dir=store.dir / job_id, spec_mode=spec_mode or resources.settings.spec_mode,
                  trace_id=job_id, on_step=lambda s, d: store.update(job_id, stage=s))
        store.update(job_id, status=res.status, stage="finished", questions=res.questions, key_facts=res.key_facts,
                     files=sorted(Path(p).name for p in res.files.values()), trace=res.trace, error=res.error,
                     finished_at=time.time())
        status = res.status
    except Exception as e:  # noqa: BLE001 — задание не должно ронять воркер
        log.exception("задание %s упало", job_id)
        store.update(job_id, status="failed", error=f"{type(e).__name__}: {e}", finished_at=time.time())
        status = "failed"
    finally:
        JOBS_RUNNING.dec()
    JOBS.labels(status).inc()
    JOB_SECONDS.observe(time.perf_counter() - t0)
    log_event(log, "job finished", job_id=job_id, status=status, seconds=round(time.perf_counter() - t0, 3))


@router.post("/jobs", response_model=JobOut, status_code=202)
async def create_job(body: JobIn, request: Request) -> JobOut:
    r = request.app.state.resources
    if not r.ready:
        raise HTTPException(503, "сервис ещё загружается")
    from bimai.pipeline import merge_answers

    text = merge_answers(body.text, body.answers)
    g = classify(text)
    GUARD.labels(g.label, g.action).inc()
    if g.label == "injection":
        JOBS.labels("rejected").inc()
        raise HTTPException(400, {"error": "запрос отклонён входным фильтром", "reasons": g.reasons})
    job_id = uuid.uuid4().hex[:12]
    job = {"job_id": job_id, "status": "queued", "stage": "", "text": text, "created_at": time.time()}
    with r.jobs.lock:
        r.jobs.jobs[job_id] = job
    r.jobs.update(job_id)
    JOBS_QUEUED.inc()
    ctx = contextvars.copy_context()             # request id переходит в поток воркера
    r.jobs.pool.submit(ctx.run, _work, r, job_id, text, body.spec_mode)
    return JobOut(**job)


@router.get("/jobs/{job_id}", response_model=JobOut)
async def get_job(job_id: str, request: Request) -> JobOut:
    j = request.app.state.resources.jobs.get(job_id)
    if j is None:
        raise HTTPException(404, f"задание {job_id} не найдено")
    return JobOut(**{k: v for k, v in j.items() if k in JobOut.model_fields})


@router.get("/jobs/{job_id}/files/{name}")
async def get_file(job_id: str, name: str, request: Request) -> FileResponse:
    store: JobStore = request.app.state.resources.jobs
    j = store.get(job_id)
    if j is None or name not in j.get("files", []):        # только файлы из списка — без обхода путей ../
        raise HTTPException(404, "нет такого файла")
    return FileResponse(store.dir / job_id / name)
