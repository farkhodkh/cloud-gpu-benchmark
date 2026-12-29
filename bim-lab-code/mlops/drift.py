"""Дрейф данных для текстового классификатора: признаки текста, PSI, KS, MMD, доменный классификатор.

Дрейф данных (data drift, covariate shift): меняется P(x) — люди пишут иначе (длиннее, латиницей, с опечатками,
о новых темах). Дрейф концепции (concept drift): меняется P(y|x) — тот же текст теперь означает другое
намерение (бизнес перенёс «экспорт в IFC» из out_of_scope в design_request). Первый виден без меток,
второй — только по меткам (обратная связь, отложенная разметка).

Офлайн (отчёт по окну трафика):
    ref = text_features(train_texts); cur = text_features(window_texts)
    psi_table(ref, cur)            # PSI по каждому признаку
    ks_table(ref, cur)             # тест Колмогорова — Смирнова (scipy)
    mmd_test(ref_texts, cur_texts) # MMD на векторах TF-IDF+SVD с перестановочным p-value
    domain_auc(ref_texts, cur_texts)  # «отличит ли классификатор старое от нового?» AUC ≈ 0.5 — дрейфа нет

Онлайн (в сервисе, без scipy/sklearn): OnlineDrift — скользящее окно признаков и PSI к эталону,
эталон (границы корзин и доли) сохраняется рядом с моделью: drift_reference.json.
"""
from __future__ import annotations

import json
import math
import re
from collections import deque
from pathlib import Path

import numpy as np

FEATURES = ("n_chars", "n_words", "digit_ratio", "latin_ratio", "upper_ratio", "punct_ratio")
_LAT = re.compile(r"[A-Za-z]")
_DIG = re.compile(r"\d")
_UP = re.compile(r"[A-ZА-ЯЁ]")
_PUN = re.compile(r"[^\w\s]")
EPS = 1e-4


def features_one(t: str) -> list[float]:
    n = max(len(t), 1)
    return [float(len(t)), float(len(t.split())), len(_DIG.findall(t)) / n, len(_LAT.findall(t)) / n,
            len(_UP.findall(t)) / n, len(_PUN.findall(t)) / n]


def text_features(texts: list[str]) -> np.ndarray:
    return np.array([features_one(t) for t in texts], dtype=np.float64)


# ---------------------------------------------------------------- PSI
def bin_edges(ref: np.ndarray, bins: int = 10) -> np.ndarray:
    """Квантильные границы по эталону; повторы убираем (у долей много нулей → одна корзина «0»)."""
    qs = np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1])
    return np.unique(qs)


def proportions(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    # корзины (e[i-1], e[i]]: при границе 0 (у latin_ratio 90 % нулей) «ровно 0» и «больше 0» — разные корзины;
    # с side="right" они слились бы, и PSI не увидел бы транслит
    idx = np.searchsorted(edges, x, side="left")
    c = np.bincount(idx, minlength=len(edges) + 1).astype(np.float64)
    return c / max(c.sum(), 1.0)


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """Population Stability Index: Σ (a − e)·ln(a/e). Практика: < 0.1 — стабильно, 0.1–0.25 — заметно,
    > 0.25 — существенный сдвиг. EPS не даёт log(0) на пустых корзинах."""
    e = np.clip(expected, EPS, None)
    a = np.clip(actual, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_table(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> dict[str, float]:
    out = {}
    for j, name in enumerate(FEATURES):
        edges = bin_edges(ref[:, j], bins)
        out[name] = round(psi(proportions(ref[:, j], edges), proportions(cur[:, j], edges)), 4)
    return out


def categorical_psi(ref_labels: list[str], cur_labels: list[str], classes: list[str]) -> float:
    """Дрейф предсказаний: PSI долей предсказанных классов (сигнал без меток, но и без причины)."""
    r = np.array([ref_labels.count(c) for c in classes], dtype=float)
    a = np.array([cur_labels.count(c) for c in classes], dtype=float)
    return round(psi(r / r.sum(), a / a.sum()), 4)


def ks_table(ref: np.ndarray, cur: np.ndarray) -> dict[str, dict[str, float]]:
    from scipy.stats import ks_2samp

    out = {}
    for j, name in enumerate(FEATURES):
        r = ks_2samp(ref[:, j], cur[:, j])
        out[name] = {"stat": round(float(r.statistic), 4), "p": float(f"{r.pvalue:.3g}")}
    return out


# ---------------------------------------------------------------- MMD и доменный классификатор
def _embedder(ref_texts: list[str], dim: int = 64, seed: int = 0):
    """TF-IDF символьных 2–4-грамм + SVD → плотные векторы. Обучается ТОЛЬКО на эталоне: новое окно
    проецируется в «старое» пространство — так и должно быть для обнаружения сдвига."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import Normalizer

    pipe = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True),
                         TruncatedSVD(n_components=dim, random_state=seed), Normalizer())
    pipe.fit(ref_texts)
    return pipe


def _mmd2(x: np.ndarray, y: np.ndarray, gamma: float) -> float:
    def k(a, b):
        d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
        return np.exp(-gamma * np.clip(d, 0, None))

    n, m = len(x), len(y)
    kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
    return float((kxx.sum() - np.trace(kxx)) / (n * (n - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                 - 2 * kxy.mean())


def mmd_test(ref_texts: list[str], cur_texts: list[str], n_perm: int = 200, seed: int = 0,
             max_n: int = 300) -> dict[str, float]:
    """Maximum Mean Discrepancy с RBF-ядром (несмещённая оценка MMD²) и перестановочным p-value.
    Ширина ядра — эвристика медианы расстояний."""
    rng = np.random.default_rng(seed)
    ref_texts = list(rng.choice(ref_texts, min(max_n, len(ref_texts)), replace=False))
    cur_texts = list(rng.choice(cur_texts, min(max_n, len(cur_texts)), replace=False))
    emb = _embedder(ref_texts, seed=seed)
    x, y = emb.transform(ref_texts), emb.transform(cur_texts)
    z = np.vstack([x, y])
    d = ((z[:, None, :] - z[None, :, :]) ** 2).sum(-1)
    gamma = 1.0 / max(np.median(d[d > 0]), 1e-6)
    stat = _mmd2(x, y, gamma)
    n = len(x)
    null = []
    for _ in range(n_perm):
        p = rng.permutation(len(z))
        null.append(_mmd2(z[p[:n]], z[p[n:]], gamma))
    pval = (1 + sum(v >= stat for v in null)) / (1 + n_perm)
    return {"mmd2": round(stat, 5), "p": round(pval, 4)}


def domain_auc(ref_texts: list[str], cur_texts: list[str], seed: int = 0) -> float:
    """Классификаторный тест: учим логрегрессию отличать эталон (0) от окна (1); AUC по 5-fold CV.
    ≈ 0.5 — неразличимы; ≥ 0.7 — заметный дрейф; признаки с большими весами объясняют, ЧТО изменилось."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline

    n = min(len(ref_texts), len(cur_texts))
    rng = np.random.default_rng(seed)
    a = list(rng.choice(ref_texts, n, replace=False))
    b = list(rng.choice(cur_texts, n, replace=False))
    pipe = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True),
                         LogisticRegression(max_iter=2000))
    return round(float(cross_val_score(pipe, a + b, [0] * n + [1] * n, cv=5, scoring="roc_auc").mean()), 4)


# ---------------------------------------------------------------- эталон и онлайн-окно
ONLINE_FEATURES = ("n_chars", "n_words", "latin_ratio", "digit_ratio")


def build_reference(texts: list[str], bins: int = 10) -> dict:
    x = text_features(texts)
    ref = {"n": len(texts), "features": {}}
    for name in ONLINE_FEATURES:
        j = FEATURES.index(name)
        edges = bin_edges(x[:, j], bins)
        ref["features"][name] = {"edges": [round(float(e), 6) for e in edges],
                                 "expected": [round(float(p), 6) for p in proportions(x[:, j], edges)],
                                 "mean": round(float(x[:, j].mean()), 4)}
    return ref


class OnlineDrift:
    """Скользящее окно последних N запросов → PSI по каждому признаку к эталону. O(N) на расчёт, без scipy."""

    def __init__(self, reference: dict, window: int = 200, min_n: int = 50):
        self.ref = reference["features"]
        self.window: deque[list[float]] = deque(maxlen=window)
        self.min_n = min_n

    @classmethod
    def from_file(cls, path: str | Path, **kw) -> OnlineDrift:
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), **kw)

    def add(self, text: str) -> None:
        f = features_one(text)
        self.window.append([f[FEATURES.index(n)] for n in ONLINE_FEATURES])

    def psi(self) -> dict[str, float]:
        if len(self.window) < self.min_n:
            return {n: math.nan for n in ONLINE_FEATURES}
        x = np.array(self.window)
        out = {}
        for j, name in enumerate(ONLINE_FEATURES):
            r = self.ref[name]
            out[name] = round(psi(np.array(r["expected"]), proportions(x[:, j], np.array(r["edges"]))), 4)
        return out


# ---------------------------------------------------------------- симуляция трафика для лабы
def shift_traffic(texts: list[str], kind: str, seed: int = 0) -> list[str]:
    """Сдвинутый трафик из обычных запросов:
    long     — перед запросом вставлено начало письма заказчика (приветствие и исходные данные);
    translit — запрос латиницей (новый клиент с телефона без кириллицы);
    terse    — обрывки из 1–2 слов."""
    rng = np.random.default_rng(seed)
    head = "Добрый день! Пишу от имени заказчика, участок 40 на 60 м, грунты суглинки. Вопрос такой: "
    tr = str.maketrans({"а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e", "ж": "zh", "з": "z",
                        "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
                        "с": "s", "т": "t", "у": "u", "ф": "f", "х": "h", "ц": "ts", "ч": "ch", "ш": "sh",
                        "щ": "sch", "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya"})
    out = []
    for t in texts:
        if kind == "long":
            out.append(head + t[0].lower() + t[1:])
        elif kind == "translit":
            out.append(t.lower().translate(tr))
        elif kind == "terse":
            w = t.split()
            k = int(rng.integers(1, 3))
            out.append(" ".join(w[:k]))
        else:
            raise ValueError(kind)
    return out
