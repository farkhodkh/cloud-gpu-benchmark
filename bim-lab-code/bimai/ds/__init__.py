"""Данные и классический ML для NormaBIM (гл. 17).

    from bimai.ds import INTENTS, load_intents
    df = load_intents()                     # pandas.DataFrame: id, text, intent, split, source, label

Модули: schema (контракт), templates (шаблоны), hand (ручной тест), dedup (дубли/почти-дубли),
build (сборка), validate (проверки), clauses (таблица пунктов), prepare (CLI пайплайна), router (быстрый
маршрутизатор намерений для Capstone).
"""
from __future__ import annotations

from pathlib import Path

from bimai import DATA_DIR
from bimai.ds.schema import ID2LABEL, INTENTS, LABEL2ID, IntentRecord

INTENTS_PATH = DATA_DIR / "intents" / "intents.jsonl"
CLAUSES_PATH = DATA_DIR / "intents" / "clauses.parquet"


def load_intents(path: Path = INTENTS_PATH):
    """Датасет намерений как DataFrame (+ колонка label: целое по порядку INTENTS)."""
    import pandas as pd

    df = pd.read_json(path, lines=True, dtype={"id": str, "text": str})
    df["label"] = df["intent"].map(LABEL2ID).astype("int64")
    return df


def load_clauses_table(path: Path = CLAUSES_PATH):
    import pandas as pd

    return pd.read_parquet(path)


__all__ = ["INTENTS", "LABEL2ID", "ID2LABEL", "IntentRecord", "INTENTS_PATH", "CLAUSES_PATH",
           "load_intents", "load_clauses_table"]
