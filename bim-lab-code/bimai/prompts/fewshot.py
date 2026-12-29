"""Выбор примеров few-shot (гл. 08): статический набор или ближайшие к запросу по смыслу."""
from __future__ import annotations

from typing import Any

import numpy as np

from bimai.interfaces import Embedder


def _tokens(text: str) -> set[str]:
    from bimai.rag import tokenize_ru
    return set(tokenize_ru(text, "stem"))


def select_examples(query: str, pool: list[dict[str, Any]], k: int = 2, *, key: str = "text",
                    embedder: Embedder | None = None) -> list[dict[str, Any]]:
    """k примеров из pool, ближайших к query. С embedder — по косинусу эмбеддингов, без — по Жаккару токенов.
    Пример, совпадающий с запросом дословно, исключается (иначе модель «подсмотрит» ответ)."""
    cand = [p for p in pool if p[key].strip() != query.strip()]
    if not cand or k <= 0:
        return []
    if embedder is not None:
        q = embedder.encode([query], "query")[0]
        m = embedder.encode([p[key] for p in cand], "query")
        scores = m @ q
    else:
        qt = _tokens(query)
        scores = np.array([len(qt & _tokens(p[key])) / max(1, len(qt | _tokens(p[key]))) for p in cand])
    return [cand[i] for i in np.argsort(-scores)[:k]]
