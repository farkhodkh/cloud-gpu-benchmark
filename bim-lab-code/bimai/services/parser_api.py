"""parser-сервис: POST /parse — текст запроса → ProjectRequest + уточняющие вопросы (гл. 09)."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from bimai.evals.guard import classify
from bimai.nlp.parser import parse_request

from .observability import GUARD, MeteredLLM
from .schemas_api import GuardInfo, ParseIn, ParseOut

router = APIRouter(tags=["parser"])


@router.post("/parse", response_model=ParseOut)
async def parse(body: ParseIn, request: Request) -> ParseOut:
    r = request.app.state.resources
    g = classify(body.text)
    GUARD.labels(g.label, g.action).inc()
    gi = GuardInfo(label=g.label, action=g.action, reasons=g.reasons)
    if g.label == "injection":
        raise HTTPException(400, {"error": "запрос отклонён входным фильтром", "guard": gi.model_dump()})
    llm = MeteredLLM(r.llm, r.settings.service_name, "parse") if (body.use_llm and r.llm is not None) else None
    pr = await run_in_threadpool(parse_request, body.text, llm)
    return ParseOut(in_scope=pr.in_scope, request=pr.request, questions=pr.questions, warnings=pr.warnings,
                    assumptions=pr.assumptions, sources=pr.sources, guard=gi)
