"""Эмбеддеры (гл. 04) и простые метрики поиска (гл. 02, 04).

    from bimai.embed import E5Embedder, make_embedder, CachedEmbedder
    emb = E5Embedder()                                   # intfloat/multilingual-e5-small, префиксы query:/passage:
    emb = make_embedder("qwen3-emb-0.6b")                # любая модель из PRESETS
    emb = CachedEmbedder(emb, "runs/cache")              # векторы фрагментов кэшируются в .npy
    q = emb.encode(["снеговая нагрузка Казань"], kind="query")      # (1, dim), норма = 1

Все эмбеддеры реализуют протокол `bimai.interfaces.Embedder`: атрибут `dim` и метод
`encode(texts, kind)`, векторы нормированы, поэтому косинус = скалярное произведение.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

Kind = Literal["query", "passage"]


# ---------------------------------------------------------------- эмбеддеры


@dataclass(frozen=True)
class EmbedPreset:
    model_name: str
    query_prefix: str = ""
    passage_prefix: str = ""
    max_seq_length: int | None = 512


# Префиксы и инструкции — из карточек моделей на Hugging Face. Без них качество заметно падает.
QWEN3_EMB_INSTRUCT = ("Instruct: Given a question about Russian building codes, "
                      "retrieve the clause of the norm that answers it\nQuery:")
PRESETS: dict[str, EmbedPreset] = {
    "e5-small": EmbedPreset("intfloat/multilingual-e5-small", "query: ", "passage: "),
    "e5-base": EmbedPreset("intfloat/multilingual-e5-base", "query: ", "passage: "),
    "e5-large": EmbedPreset("intfloat/multilingual-e5-large", "query: ", "passage: "),
    "minilm-multi": EmbedPreset("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", max_seq_length=128),
    "bge-m3": EmbedPreset("BAAI/bge-m3"),
    "user-bge-m3": EmbedPreset("deepvk/USER-bge-m3"),
    "qwen3-emb-0.6b": EmbedPreset("Qwen/Qwen3-Embedding-0.6B", QWEN3_EMB_INSTRUCT, ""),
}


class STEmbedder:
    """Любая модель sentence-transformers с настраиваемыми префиксами для запроса и фрагмента."""

    def __init__(self, model_name: str, query_prefix: str = "", passage_prefix: str = "",
                 device: str | None = None, max_seq_length: int | None = 512, batch_size: int = 32):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.prefixes = {"query": query_prefix, "passage": passage_prefix}
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name, device=device)
        if max_seq_length:
            self.model.max_seq_length = max_seq_length
        self.dim = int(self.model.get_embedding_dimension() if hasattr(self.model, "get_embedding_dimension")
                       else self.model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str], kind: Kind) -> np.ndarray:
        prefixed = [f"{self.prefixes[kind]}{t}" for t in texts]
        v = self.model.encode(prefixed, batch_size=self.batch_size, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(v, dtype=np.float32)


class E5Embedder(STEmbedder):
    """intfloat/multilingual-e5-* : перед текстом обязательно 'query: ' или 'passage: '."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small", device: str | None = None):
        super().__init__(model_name, "query: ", "passage: ", device=device, max_seq_length=512)


def make_embedder(name: str, device: str | None = None, **kw) -> STEmbedder:
    """Эмбеддер по короткому имени из PRESETS или по полному имени модели (без префиксов)."""
    p = PRESETS.get(name, EmbedPreset(name))
    return STEmbedder(p.model_name, p.query_prefix, p.passage_prefix, device=device,
                      max_seq_length=kw.pop("max_seq_length", p.max_seq_length), **kw)


class CachedEmbedder:
    """Обёртка с кэшем на диске: повторный запуск лабы не пересчитывает векторы корпуса.

    Ключ файла — sha256 от (модель, вид текста, префикс, хеши всех текстов). Поменяли модель,
    префикс или хотя бы один фрагмент — ключ другой, кэш не используется по ошибке."""

    def __init__(self, embedder, cache_dir: str | Path, kinds: tuple[str, ...] = ("passage",)):
        self.inner = embedder
        self.dim = embedder.dim
        self.model_name = getattr(embedder, "model_name", type(embedder).__name__)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.kinds = kinds
        self.hits = self.misses = 0

    def key(self, texts: list[str], kind: str) -> str:
        h = hashlib.sha256()
        prefix = getattr(self.inner, "prefixes", {}).get(kind, "")
        h.update(json.dumps([self.model_name, kind, prefix]).encode())
        for t in texts:
            h.update(hashlib.sha256(t.encode("utf-8")).digest())
        return h.hexdigest()[:24]

    def encode(self, texts: list[str], kind: Kind) -> np.ndarray:
        if kind not in self.kinds:
            return self.inner.encode(texts, kind)
        path = self.cache_dir / f"{self.model_name.replace('/', '__')}-{kind}-{self.key(texts, kind)}.npy"
        if path.exists():
            self.hits += 1
            return np.load(path)
        self.misses += 1
        v = self.inner.encode(texts, kind)
        np.save(path, v)
        return v


# ---------------------------------------------------------------- эталон и метрики поиска


def load_golden(path: str | Path | None = None) -> list[dict]:
    """Эталонные вопросы data/golden/retrieval_qa.jsonl: id, question, gold=[{doc_id, clause_id}], answer."""
    from . import GOLDEN_DIR

    p = Path(path) if path else GOLDEN_DIR / "retrieval_qa.jsonl"
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


Key = tuple[str, str]


def _as_set(item) -> frozenset:
    """Элемент выдачи: один пункт (doc_id, clause_id) или фрагмент — набор пунктов."""
    if isinstance(item, tuple) and len(item) == 2 and all(isinstance(x, str) for x in item):
        return frozenset([item])
    return frozenset(item)


def dedup_keys(items: list) -> list:
    """Убирает повторы, сохраняя порядок (дети одного родителя, перекрывающиеся окна)."""
    seen, out = set(), []
    for k in items:
        h = _as_set(k)
        if h not in seen:
            seen.add(h)
            out.append(k)
    return out


def ranking_metrics(ranked: list[list], gold: list[list[Key]], ks: tuple[int, ...] = (1, 5, 10)) -> dict[str, float]:
    """Метрики по пунктам норм. ranked[i] — выдача для вопроса i: список пунктов (doc_id, clause_id)
    или список фрагментов, каждый — набор пунктов. k считается в элементах выдачи (фрагментах):
    именно столько кусков текста попадёт в контекст LLM.

    recall@k — доля эталонных пунктов вопроса, покрытых топ-k (среднее по вопросам);
    hit@k    — доля вопросов, где топ-k покрывает хотя бы один эталонный пункт;
    MRR      — среднее 1/ранг первого элемента с эталонным пунктом (0, если не найден);
    nDCG@k   — выгода элемента = 1, если он добавляет новый эталонный пункт, дисконт 1/log2(ранг+1);
               идеал — по одному эталонному пункту на каждой из первых позиций."""
    out: dict[str, float] = {}
    n = len(ranked)
    sets = [[_as_set(x) for x in dedup_keys(r)] for r in ranked]
    for k in ks:
        rec = hit = ndcg = 0.0
        for r, g in zip(sets, gold):
            gs, covered, dcg = set(g), set(), 0.0
            for i, item in enumerate(r[:k]):
                new = (item & gs) - covered
                dcg += (1.0 if new else 0.0) / np.log2(i + 2)
                covered |= new
            idcg = sum(1 / np.log2(i + 2) for i in range(min(len(gs), k)))
            rec += len(covered) / len(gs)
            hit += bool(covered)
            ndcg += dcg / idcg
        out[f"recall@{k}"] = rec / n
        out[f"hit@{k}"] = hit / n
        out[f"ndcg@{k}"] = ndcg / n
    mrr = 0.0
    for r, g in zip(sets, gold):
        gs = set(g)
        for i, item in enumerate(r):
            if item & gs:
                mrr += 1 / (i + 1)
                break
    out["mrr"] = mrr / n
    return out
