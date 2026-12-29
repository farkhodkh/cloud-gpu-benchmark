"""LLM-as-judge и его калибровка (гл. 15).

Судья — модель, которая по рубрике (промпт judge@1.0.0 из реестра гл. 08) решает, подтверждается ли ответ
контекстом. Судье нельзя верить на слово: его сравнивают с разметкой людей на небольшом наборе и считают
согласие (accuracy, каппа Коэна). Здесь «человеческая» разметка получена ПО ПОСТРОЕНИЮ:
- верный ответ  — извлечён из пункта нормы со ссылкой (label = True);
- число искажено — то же предложение, но одно число заменено (label = False);
- без ссылки    — верный текст, но ссылка удалена (label = False: правило курса «число без ссылки — брак»).
Так набор дешёвый и однозначный; в реальном проекте 50–200 ответов размечают инженеры.

Типичные перекосы судей: снисходительность (leniency — почти всё «верно»), предпочтение длинных ответов
(verbosity bias), предпочтение своих же ответов (self-preference), чувствительность к порядку вариантов.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from bimai.interfaces import LLMClient, Retriever
from bimai.llm import extract_json
from bimai.rag import CITE_RE, REFUSAL, build_context, numbers_in


@dataclass
class JudgeItem:
    qid: str
    question: str
    answer: str
    blocks: list
    label: bool
    kind: str          # good | wrong_number | no_citation


def _corrupt(answer: str, context_text: str) -> str | None:
    """Заменить первое число-значение ответа другим, которого нет в тексте контекста."""
    support = numbers_in(context_text)
    values = numbers_in(CITE_RE.sub("", answer))   # без номеров таблиц и пунктов («Таблица 12.4» — не значение)
    cites = [m.span() for m in CITE_RE.finditer(answer)]
    for m in re.finditer(r"(?<![\w.])\d+(?:[.,]\d+)?", answer):
        if any(a <= m.start() < b for a, b in cites):
            continue
        v = float(m.group(0).replace(",", "."))
        if round(v, 6) not in values:
            continue
        for cand in (v * 2, v + 0.7, v + 13):
            c = round(cand, 2)
            if c not in support:
                new = f"{c:g}".replace(".", "," if "," in m.group(0) else ".")
                return answer[:m.start()] + new + answer[m.end():]
    return None


def build_judge_set(golden: list[dict[str, Any]], retriever: Retriever, *, n: int = 20) -> list[JudgeItem]:
    from bimai.services.llm_backend import extractive_answer

    items: list[JudgeItem] = []
    for g in golden:
        if len({it.qid for it in items}) >= n:
            break
        blocks = build_context(retriever.retrieve(g["question"], 5), budget_tokens=1500)
        good = extractive_answer(g["question"], blocks)
        if good == REFUSAL or not numbers_in(CITE_RE.sub("", good)):
            continue
        # искажённое число не должно встречаться ни в одном блоке контекста и в вопросе — иначе «искажение»
        # может случайно оказаться верным значением из соседней строки таблицы
        support_text = " ".join(b.text for b in blocks) + " " + g["question"]
        bad = _corrupt(good, support_text)
        if bad is None:
            continue
        items += [JudgeItem(g["id"], g["question"], good, blocks, True, "good"),
                  JudgeItem(g["id"], g["question"], bad, blocks, False, "wrong_number"),
                  JudgeItem(g["id"], g["question"], CITE_RE.sub("", good).strip(), blocks, False, "no_citation")]
    return items


def judge_one(llm: LLMClient, item: JudgeItem, prompt_version: str | None = None) -> dict[str, Any] | None:
    from bimai.prompts import get_registry

    p = get_registry().get("judge", prompt_version)
    msgs = p.render(question=item.question, answer=item.answer, context=item.blocks).messages
    res = llm.chat(msgs, temperature=0.0, max_tokens=300)
    try:
        v = extract_json(res.text)
        return {"faithful": bool(v.get("faithful")), "score": v.get("score"), "raw": res.text[:200]}
    except ValueError:
        return None                                   # судья не выдал JSON — это тоже метрика


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    if n == 0:
        return 0.0
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def agreement(items: list[JudgeItem], verdicts: list[dict[str, Any] | None]) -> dict[str, Any]:
    """Согласие судьи с разметкой. Нет JSON → считаем «верно» (худший случай для безопасности: брак пропущен)."""
    pred = [bool(v["faithful"]) if v else True for v in verdicts]
    gold = [it.label for it in items]
    by_kind: dict[str, list[bool]] = {}
    for it, p in zip(items, pred):
        by_kind.setdefault(it.kind, []).append(p == it.label)
    return {"n": len(items), "accuracy": sum(p == g for p, g in zip(pred, gold)) / max(1, len(items)),
            "kappa": cohen_kappa(pred, gold), "parse_failures": sum(v is None for v in verdicts),
            "says_faithful_rate": sum(pred) / max(1, len(pred)),
            "accuracy_by_kind": {k: sum(v) / len(v) for k, v in by_kind.items()}}
