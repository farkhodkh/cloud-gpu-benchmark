"""Быстрый маршрутизатор намерений перед LLM (гл. 17 → Capstone гл. 16).

TF-IDF (слова + символьные n-граммы) + логистическая регрессия: ~0.1 мс на запрос на CPU, без GPU.
Маршрутизатор решает, КУДА отправить запрос, и экономит вызовы LLM:

    out_of_scope (уверенно)      → вежливый отказ сразу, без поиска и LLM;
    norms_question               → RAG по нормам (гл. 06);
    documentation_request        → разделы документации (UN-07, гл. 06/12);
    design_request               → полный конвейер: разбор (гл. 09) → спецификация → агенты (гл. 12);
    load_calculation             → расчётчик (гл. 12) после разбора параметров;
    estimate_request             → сметчик (гл. 12);
    уверенность < порога         → решает LLM/парсер гл. 09 (запасной путь).

    from bimai.ds.router import IntentRouter
    router = IntentRouter.load("runs/ch17/intent_clf.skops")
    router.route("Сколько стоит однушка в Казани?")   # RouteDecision(intent='out_of_scope', ...)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

HANDLERS = {
    "norms_question": "rag",
    "documentation_request": "doc_sections",
    "design_request": "design_pipeline",
    "load_calculation": "loads_agent",
    "estimate_request": "estimator_agent",
    "out_of_scope": "refuse",
}


def make_intent_pipeline(alpha: float = 0.1, char_ngrams: tuple[int, int] = (2, 5), min_df: int = 1,
                         class_weight: str | None = "balanced") -> Pipeline:
    """Эталонный конвейер лабы 17.4. alpha = 1/C (в scikit-learn 1.10 параметр C у LogisticRegression устарел)."""
    features = FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=min_df,
                                 token_pattern=r"(?u)\b\w+\b")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=char_ngrams, sublinear_tf=True, min_df=min_df)),
    ])
    clf = LogisticRegression(alpha=alpha, max_iter=3000, class_weight=class_weight)
    return Pipeline([("features", features), ("clf", clf)])


@dataclass(frozen=True)
class RouteDecision:
    intent: str
    confidence: float
    handler: str
    use_llm_fallback: bool


class IntentRouter:
    def __init__(self, pipeline: Pipeline, threshold: float = 0.5):
        self.pipeline = pipeline
        self.threshold = threshold
        self.classes = [str(c) for c in pipeline.classes_]

    def route_many(self, texts: list[str]) -> list[RouteDecision]:
        proba = self.pipeline.predict_proba(texts)
        out = []
        for row in proba:
            k = int(np.argmax(row))
            intent, conf = self.classes[k], float(row[k])
            low = conf < self.threshold
            out.append(RouteDecision(intent, round(conf, 4), "llm_classify" if low else HANDLERS[intent], low))
        return out

    def route(self, text: str) -> RouteDecision:
        return self.route_many([text])[0]

    # ---------------------------------------------------------------- сохранение
    def save(self, path: str | Path) -> None:
        """skops — безопасный формат: при загрузке не исполняется произвольный код (в отличие от pickle/joblib)."""
        import skops.io as sio

        import zipfile

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        sio.dump(self.pipeline, path, compression=zipfile.ZIP_DEFLATED)   # без сжатия словарь TF-IDF ~18 МБ

    @classmethod
    def load(cls, path: str | Path, threshold: float = 0.5) -> IntentRouter:
        import skops.io as sio

        untrusted = sio.get_untrusted_types(file=path)
        allowed = {"numpy.dtype", "numpy.float64", "numpy.int64", "sklearn.feature_extraction.text.TfidfVectorizer",
                   "sklearn.pipeline.FeatureUnion", "sklearn.pipeline.Pipeline",
                   "sklearn.linear_model._logistic.LogisticRegression", "builtins.str"}
        unknown = [t for t in untrusted if t not in allowed]
        if unknown:
            raise ValueError(f"в файле модели неожиданные типы: {unknown}")
        return cls(sio.load(path, trusted=untrusted), threshold)
