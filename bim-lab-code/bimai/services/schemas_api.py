"""Контракты HTTP API (pydantic → OpenAPI-схема на /docs и /openapi.json). Клиенты и другие сервисы
зависят от этих моделей, а не от внутренних классов: внутренности можно менять, не ломая API."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from bimai.schemas import Citation, Hit, ProjectRequest


class GuardInfo(BaseModel):
    label: str
    action: str
    reasons: list[str] = Field(default_factory=list)


class SearchIn(BaseModel):
    query: str = Field(min_length=2, max_length=2000, examples=["вес снегового покрова IV район"])
    k: int = Field(5, ge=1, le=50)
    where: dict[str, Any] | None = Field(None, examples=[{"doc_id": "UN-02"}])


class SearchOut(BaseModel):
    hits: list[Hit]
    retriever: str
    took_ms: float


class AnswerIn(BaseModel):
    question: str = Field(min_length=2, max_length=2000, examples=["Какой вес снегового покрова для IV района?"])
    k: int = Field(5, ge=1, le=20)


class AnswerOut(BaseModel):
    answer: str
    citations: list[Citation]
    grounded: bool
    grounding_reason: str = ""
    outcome: Literal["ok", "refusal", "ungrounded", "out_of_scope"]
    guard: GuardInfo
    prompt: str = ""
    model: str = ""
    latency_ms: dict[str, float] = Field(default_factory=dict)


class ParseIn(BaseModel):
    text: str = Field(min_length=2, max_length=4000)
    use_llm: bool = False


class ParseOut(BaseModel):
    in_scope: bool
    request: ProjectRequest
    questions: list[str]
    warnings: list[str]
    assumptions: list[str]
    sources: dict[str, str]
    guard: GuardInfo


class JobIn(BaseModel):
    text: str = Field(min_length=2, max_length=4000,
                      examples=["Жилой дом 9 этажей в Казани, 36×14 м, монолитный каркас, суглинок"])
    answers: list[str] = Field(default_factory=list, description="ответы на уточняющие вопросы прошлого задания")
    spec_mode: Literal["auto", "llm", "fallback"] | None = None


class JobOut(BaseModel):
    job_id: str
    status: Literal["queued", "running", "done", "needs_input", "out_of_scope", "failed", "rejected"]
    stage: str = ""
    text: str = ""
    questions: list[str] = Field(default_factory=list)
    key_facts: dict[str, Any] = Field(default_factory=dict)
    files: list[str] = Field(default_factory=list)
    trace: list[dict[str, Any]] = Field(default_factory=list)
    error: str = ""
    created_at: float = 0.0
    finished_at: float | None = None
