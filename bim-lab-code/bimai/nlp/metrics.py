"""Оценка извлечения слотов на эталоне data/golden/requests.jsonl.

Правила подсчёта (для каждого запроса «по теме» и каждого слота):
- предсказано значение и оно совпало с эталоном → TP;
- предсказано значение, а в эталоне null или другое значение → FP;
- в эталоне есть значение, а предсказание null или другое → FN.
Неверное значение даёт сразу FP и FN: «сказал не то» хуже, чем «промолчал».
Числа сравниваются с допуском 1 %. Exact match — все 11 слотов запроса верны.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bimai import GOLDEN_DIR

from .rules import SLOTS

REQUESTS_PATH = GOLDEN_DIR / "requests.jsonl"


def load_requests(split: str | None = None, path: Path = REQUESTS_PATH) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if split is None or r["split"] == split]


def flat_gold(row: dict[str, Any]) -> dict[str, Any]:
    g = dict(row["gold"])
    site = g.pop("site", {}) or {}
    g["city"], g["soil"] = site.get("city"), site.get("soil")
    return g


def same(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 0.01 * max(abs(float(b)), 1e-9)
    return str(a).strip().lower() == str(b).strip().lower()


@dataclass
class SlotReport:
    tp: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    fp: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    fn: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    exact: int = 0
    n: int = 0
    scope_correct: int = 0
    scope_n: int = 0
    errors: list[tuple[str, str, Any, Any]] = field(default_factory=list)  # (id, slot, pred, gold)

    @staticmethod
    def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return p, r, f

    def micro(self) -> tuple[float, float, float]:
        return self._prf(sum(self.tp.values()), sum(self.fp.values()), sum(self.fn.values()))

    def per_slot(self) -> dict[str, tuple[float, float, float]]:
        return {s: self._prf(self.tp[s], self.fp[s], self.fn[s]) for s in SLOTS}

    @property
    def exact_match(self) -> float:
        return self.exact / self.n if self.n else 0.0

    @property
    def scope_accuracy(self) -> float:
        return self.scope_correct / self.scope_n if self.scope_n else 0.0

    def summary(self) -> dict[str, float]:
        p, r, f = self.micro()
        return {"P": p, "R": r, "F1": f, "EM": self.exact_match, "scope_acc": self.scope_accuracy}


def score(rows: list[dict[str, Any]], preds: list[dict[str, Any]], in_scope_pred: list[bool]) -> SlotReport:
    """rows — эталон, preds — плоские словари слотов, in_scope_pred — решение фильтра «по теме»."""
    rep = SlotReport()
    for row, pred, scope in zip(rows, preds, in_scope_pred, strict=True):
        rep.scope_n += 1
        rep.scope_correct += int(scope == row["in_scope"])
        if not row["in_scope"]:
            continue
        gold = flat_gold(row)
        rep.n += 1
        ok_all = True
        for s in SLOTS:
            p, g = pred.get(s), gold.get(s)
            if same(p, g):
                if g is not None:
                    rep.tp[s] += 1
                continue
            ok_all = False
            rep.errors.append((row["id"], s, p, g))
            if p is not None:
                rep.fp[s] += 1
            if g is not None:
                rep.fn[s] += 1
        rep.exact += int(ok_all)
    return rep


def format_report(rep: SlotReport, title: str) -> str:
    p, r, f = rep.micro()
    lines = [f"== {title}: запросов по теме {rep.n}, всего {rep.scope_n}",
             f"slot P={p:.3f} R={r:.3f} F1={f:.3f} | exact match={rep.exact_match:.3f} | "
             f"фильтр «по теме» acc={rep.scope_accuracy:.3f}"]
    lines.append(f"{'слот':18}{'P':>6}{'R':>6}{'F1':>6}   TP/FP/FN")
    for s, (sp, sr, sf) in rep.per_slot().items():
        lines.append(f"{s:18}{sp:6.2f}{sr:6.2f}{sf:6.2f}   {rep.tp[s]}/{rep.fp[s]}/{rep.fn[s]}")
    return "\n".join(lines)
