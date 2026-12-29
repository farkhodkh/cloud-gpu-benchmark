"""Таблица пунктов корпуса с признаками (гл. 17) → bimai/data/intents/clauses.parquet.

Колонки:
    doc_id, clause_id, section, text   — из bimai.corpus.load_clauses (гл. 03)
    topic        — тема документа (метка для классификатора «тип документа», лаба 17.4)
    n_chars, n_words, n_numbers, n_lines — простые числовые признаки
    has_table    — есть ли в пункте markdown-таблица
    has_formula  — есть ли формула (знак «=» между буквами/числами)
    depth        — глубина номера пункта: «5.2» → 2, «5.2.1» → 3
"""
from __future__ import annotations

import re

import pandas as pd

from bimai.corpus import load_clauses

TOPIC_BY_DOC = {
    "UN-01": "residential",      # жилые здания
    "UN-02": "loads",            # нагрузки и воздействия, климат
    "UN-03": "foundations",      # основания
    "UN-04": "concrete",         # железобетон
    "UN-05": "masonry",          # каменные конструкции
    "UN-06": "fire",             # пожарная безопасность
    "UN-07": "documentation",    # состав разделов
    "UN-08": "estimate",         # сметы
    "UN-09": "thermal",          # тепловая защита
}
_NUM = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?")
_FORMULA = re.compile(r"[\wα-ωΑ-Ω)]\s*=\s*[\w(α-ωΑ-Ω]")


def clauses_frame() -> pd.DataFrame:
    rows = []
    for c in load_clauses():
        t = c.text
        rows.append({
            "doc_id": c.doc_id, "clause_id": c.clause_id, "section": c.section, "text": t,
            "topic": TOPIC_BY_DOC[c.doc_id],
            "n_chars": len(t), "n_words": len(t.split()), "n_numbers": len(_NUM.findall(t)),
            "n_lines": t.count("\n") + 1,
            "has_table": bool(re.search(r"^\|.*\|\s*$", t, re.M)),
            "has_formula": bool(_FORMULA.search(t)),
            "depth": c.clause_id.count(".") + 1,
        })
    df = pd.DataFrame(rows)
    # компактные типы: категории вместо строк, малые целые вместо int64 (см. лабу 17.3)
    for col in ("doc_id", "section", "topic"):
        df[col] = df[col].astype("category")
    for col in ("n_chars", "n_words", "n_numbers", "n_lines"):
        df[col] = pd.to_numeric(df[col], downcast="unsigned")
    df["depth"] = df["depth"].astype("uint8")
    return df
