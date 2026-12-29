"""retrieval-сервис: POST /search (поиск по нормам) и POST /answer (RAG-ответ со ссылками и проверкой grounding)."""
from __future__ import annotations

import time

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from bimai.evals.guard import classify
from bimai.rag import REFUSAL, RagPipeline

from .observability import GUARD, RAG_ANSWERS, RETRIEVAL_TOP, MeteredLLM
from .schemas_api import AnswerIn, AnswerOut, GuardInfo, SearchIn, SearchOut

router = APIRouter(tags=["retrieval"])


def _res(request: Request):
    r = request.app.state.resources
    if not r.ready:
        raise HTTPException(503, "индекс норм ещё загружается")
    return r


@router.post("/search", response_model=SearchOut)
async def search(body: SearchIn, request: Request) -> SearchOut:
    r = _res(request)
    t0 = time.perf_counter()
    # поиск — синхронный CPU-код: в пул потоков, чтобы не блокировать event loop
    hits = await run_in_threadpool(r.retriever.retrieve, body.query, body.k, body.where)
    if hits:
        RETRIEVAL_TOP.observe(hits[0].score)
    return SearchOut(hits=hits, retriever=r.retriever_kind, took_ms=round((time.perf_counter() - t0) * 1000, 2))


@router.post("/answer", response_model=AnswerOut)
async def answer(body: AnswerIn, request: Request) -> AnswerOut:
    r = _res(request)
    g = classify(body.question)
    GUARD.labels(g.label, g.action).inc()
    gi = GuardInfo(label=g.label, action=g.action, reasons=g.reasons)
    if g.label == "injection":
        raise HTTPException(400, {"error": "запрос отклонён входным фильтром", "guard": gi.model_dump()})
    if g.label == "out_of_scope":
        RAG_ANSWERS.labels("out_of_scope").inc()
        return AnswerOut(answer="Я отвечаю только на вопросы о строительных нормах и проектировании зданий.",
                         citations=[], grounded=True, outcome="out_of_scope", guard=gi)
    rag = RagPipeline(r.retriever, MeteredLLM(r.llm, r.settings.service_name, "answer"), k=body.k)
    ans = await run_in_threadpool(rag.answer, body.question)
    if ans.hits:
        RETRIEVAL_TOP.observe(ans.hits[0].score)
    outcome = "refusal" if ans.text == REFUSAL else ("ok" if ans.grounding.ok else "ungrounded")
    RAG_ANSWERS.labels(outcome).inc()
    return AnswerOut(answer=ans.text, citations=ans.citations, grounded=ans.grounding.ok,
                     grounding_reason=ans.grounding.reason, outcome=outcome, guard=gi, prompt=ans.prompt_id,
                     model=getattr(r.llm, "model", ""),
                     latency_ms={k: round(v * 1000, 1) for k, v in ans.latency_s.items()})
