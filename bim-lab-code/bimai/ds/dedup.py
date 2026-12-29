"""Дубли и почти-дубли текстов (гл. 17).

Утечка (data leakage) в NLP чаще всего выглядит так: в train и test лежат одна и та же фраза или фраза,
отличающаяся одной буквой/числом. Модель «узнаёт» её, и метрика на тесте завышена.

Два уровня проверки:
1. **Точный дубль после нормализации** — нижний регистр, ё→е, только буквы и цифры, один пробел.
   «Дом 9 этажей, Казань!» и «дом 9 этажей казань» — один и тот же текст.
2. **Почти-дубль** — коэффициент Жаккара по множествам символьных 3-грамм:
   J(A, B) = |A ∩ B| / |A ∪ B|. Считается матрично: бинарная матрица n-грамм X (строки — тексты),
   |A ∩ B| = (X_a · X_bᵀ), |A ∪ B| = |A| + |B| − |A ∩ B|. Для 2000 × 200 текстов это миллисекунды.
"""
from __future__ import annotations

import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

NEAR_DUP_THRESHOLD = 0.5   # подобран в лабе 17.5 по парам у границы: ≥ 0.5 — перефразы одной фразы

_NON_WORD = re.compile(r"[^0-9a-zа-я]+")


def normalize(text: str) -> str:
    t = text.lower().replace("ё", "е").replace("×", "x")
    return _NON_WORD.sub(" ", t).strip()


def _binary_ngrams(a: list[str], b: list[str], n: int = 3) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    vec = CountVectorizer(analyzer="char_wb", ngram_range=(n, n), binary=True, lowercase=False, dtype=np.float32)
    vec.fit([normalize(t) for t in a + b])
    xa = vec.transform([normalize(t) for t in a]).tocsr()
    xb = vec.transform([normalize(t) for t in b]).tocsr()
    return xa, xb


def jaccard_matrix(a: list[str], b: list[str], n: int = 3) -> np.ndarray:
    """Плотная матрица Жаккара len(a) × len(b) по символьным n-граммам."""
    if not a or not b:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    xa, xb = _binary_ngrams(a, b, n)
    inter = (xa @ xb.T).toarray()
    size_a = np.asarray(xa.sum(axis=1)).ravel()[:, None]
    size_b = np.asarray(xb.sum(axis=1)).ravel()[None, :]
    union = size_a + size_b - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def max_similarity(a: list[str], b: list[str], n: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Для каждого текста из a — максимальный Жаккар с b и индекс ближайшего."""
    m = jaccard_matrix(a, b, n)
    if m.size == 0:
        return np.zeros(len(a), dtype=np.float32), np.full(len(a), -1)
    return m.max(axis=1), m.argmax(axis=1)


def near_dup_pairs(a: list[str], b: list[str], threshold: float = NEAR_DUP_THRESHOLD) -> list[tuple[int, int, float]]:
    m = jaccard_matrix(a, b)
    ii, jj = np.nonzero(m >= threshold)
    return sorted(((int(i), int(j), float(m[i, j])) for i, j in zip(ii, jj)), key=lambda x: -x[2])
