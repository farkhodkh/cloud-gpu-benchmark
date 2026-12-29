"""Тесты промптов (гл. 08): эталонные случаи + проверки + сравнение версий.

    cases = [PromptCase("snow", {"question": "..."}, checks=["has_citation", "contains:2.0"])]
    rep = run_cases(llm, reg.get("norms_qa", "1.1.0"), cases, prepare=add_context)
    print(summarize(rep)); print(diff_reports(rep_v1, rep_v2))
Проверки (строки): has_citation | no_citation | refusal | contains:<текст> | number:<число> | not_contains:<текст> |
json | schema:<module:Class> | grounded (нужен prepare, кладущий context в vars).
"""
from __future__ import annotations

import importlib
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from bimai.interfaces import LLMClient

from .registry import PromptTemplate


@dataclass
class PromptCase:
    id: str
    vars: dict[str, Any]
    checks: list[str]


@dataclass
class CaseResult:
    id: str
    output: str
    passed: dict[str, bool]
    latency_s: float
    ok: bool = field(init=False)

    def __post_init__(self) -> None:
        self.ok = all(self.passed.values())


@dataclass
class Report:
    prompt_ref: str
    results: list[CaseResult]


def _schema(path: str):
    mod, cls = path.split(":")
    return getattr(importlib.import_module(mod), cls)


def check(name: str, output: str, vars: dict[str, Any]) -> bool:
    from bimai.llm import extract_json
    from bimai.rag import REFUSAL, check_grounding, extract_citations, numbers_in

    kind, _, arg = name.partition(":")
    if kind == "has_citation":
        return bool(extract_citations(output))
    if kind == "no_citation":
        return not extract_citations(output)
    if kind == "refusal":
        return REFUSAL.rstrip(".") in output
    if kind == "contains":
        return arg.lower() in output.lower()
    if kind == "number":                       # число есть в ответе (номера пунктов и ссылки не считаются)
        return round(float(arg), 6) in numbers_in(output)
    if kind == "not_contains":
        return arg.lower() not in output.lower()
    if kind in ("json", "schema"):
        try:
            obj = extract_json(output)
        except ValueError:
            return False
        if kind == "json":
            return True
        try:
            _schema(arg).model_validate({**vars.get("defaults", {}), **obj})
            return True
        except Exception:
            return False
    if kind == "grounded":
        return check_grounding(output, vars["context"], question=vars.get("question", "")).ok
    raise ValueError(f"неизвестная проверка {name!r}")


def run_cases(llm: LLMClient, prompt: PromptTemplate, cases: list[PromptCase], *,
              prepare: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
              max_tokens: int | None = None) -> Report:
    results = []
    for c in cases:
        v = prepare(dict(c.vars)) if prepare else dict(c.vars)
        msgs = prompt.render(**v).messages
        t0 = time.perf_counter()
        out = llm.chat(msgs, temperature=0.0, max_tokens=max_tokens or prompt.params.get("max_tokens", 300)).text
        results.append(CaseResult(c.id, out, {ch: check(ch, out, v) for ch in c.checks}, time.perf_counter() - t0))
    return Report(prompt.ref, results)


def summarize(rep: Report) -> dict[str, Any]:
    names = sorted({k for r in rep.results for k in r.passed})
    out: dict[str, Any] = {"prompt": rep.prompt_ref, "cases": len(rep.results),
                           "pass_all": sum(r.ok for r in rep.results)}
    for n in names:
        vals = [r.passed[n] for r in rep.results if n in r.passed]
        out[n] = round(sum(vals) / len(vals), 3)
    out["latency_s"] = round(sum(r.latency_s for r in rep.results) / max(1, len(rep.results)), 2)
    return out


def diff_reports(a: Report, b: Report) -> list[str]:
    """Регрессии и улучшения по случаям: какая проверка сменила результат между версиями."""
    lines = []
    rb = {r.id: r for r in b.results}
    for ra in a.results:
        if (r2 := rb.get(ra.id)) is None:
            continue
        for name, va in ra.passed.items():
            vb = r2.passed.get(name)
            if vb is not None and vb != va:
                lines.append(f"{ra.id:6s} {name:14s} {'PASS' if va else 'fail'} → {'PASS' if vb else 'fail'}"
                             f"{'   регрессия' if va and not vb else ''}")
    return lines
