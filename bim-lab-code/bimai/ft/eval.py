"""Оценка модели до и после дообучения на holdout: доля валидного JSON, slot F1, exact match, задержка.

Одна функция для любого LLMClient: база, база + LoRA-адаптер, слитая модель, vLLM-эндпоинт.
"""
from __future__ import annotations

import statistics
from typing import Any

from bimai.interfaces import LLMClient
from bimai.nlp.llm_extract import extract_llm
from bimai.nlp.metrics import SlotReport, load_requests, score

from .dataset import SYSTEM_FT


def evaluate(client: LLMClient, *, split: str = "holdout", system: str = SYSTEM_FT, few_shot: bool = False,
             max_tokens: int = 200) -> tuple[dict[str, Any], SlotReport]:
    rows = load_requests(split)
    res = [extract_llm(r["text"], client, few_shot=few_shot, system=system, max_tokens=max_tokens) for r in rows]
    rep = score(rows, [x.slots for x in res], [x.in_scope for x in res])
    lat = [x.latency_s for x in res]
    summary = {
        **rep.summary(),
        "valid_json": sum(x.valid_json for x in res) / len(res),
        "p50_s": statistics.median(lat),
        "out_tokens": statistics.mean(x.output_tokens for x in res),
    }
    return summary, rep


def fmt_row(name: str, s: dict[str, Any]) -> str:
    return (f"{name:34} {s['valid_json']:5.0%} {s['P']:6.3f} {s['R']:6.3f} {s['F1']:6.3f} {s['EM']:6.3f} "
            f"{s['scope_acc']:6.3f} {s['p50_s']:6.2f} {s['out_tokens']:5.0f}")


HEADER = f"{'модель':34} {'JSON':>5} {'P':>6} {'R':>6} {'F1':>6} {'EM':>6} {'scope':>6} {'p50,с':>6} {'ток.':>5}"
