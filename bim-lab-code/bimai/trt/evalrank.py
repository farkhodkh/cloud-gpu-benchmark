"""Качество реранкинга на эталоне retrieval_qa (80 вопросов, гл. 04/06) для любого бэкенда (гл. 21).

Кандидатов (top-20 гибрида E5 + BM25 из гл. 06) считаем один раз и кэшируем. Дальше любой «оценщик»
score_fn(query, texts) -> np.ndarray переставляет тех же 20 кандидатов, и мы сравниваем:
- качество: MRR, recall@1, recall@5 по эталонным пунктам (как в лабе 06.1);
- согласие с эталоном PyTorch FP32: совпадение top-1, Kendall τ, max |Δ score|.
Так квантизация или TensorRT оцениваются по тому, что важно продукту, а не только по «косинусу».

    cands = load_candidates()                        # строит при первом вызове (~1 мин на CPU)
    ref = score_all(cands, torch_score_fn)           # эталон
    m = rank_metrics(cands, score_all(cands, ort_score_fn), ref)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

CAND_PATH = Path("runs/ch21/candidates.json")
ScoreFn = Callable[[str, list[str]], np.ndarray]


def build_candidates(path: Path = CAND_PATH, fetch_k: int = 20) -> list[dict]:
    from bimai import GOLDEN_DIR
    from bimai.chunking import chunk_by_clause
    from bimai.corpus import load_clauses
    from bimai.embed import E5Embedder
    from bimai.rag import Bm25Retriever, DenseRetriever, HybridRetriever
    from bimai.store import FaissStore

    chunks = chunk_by_clause(load_clauses())
    golden = [json.loads(x) for x in open(GOLDEN_DIR / "retrieval_qa.jsonl", encoding="utf-8")]
    emb = E5Embedder()
    hyb = HybridRetriever([DenseRetriever(emb, FaissStore(emb.dim, "flat"), chunks),
                           Bm25Retriever(chunks, mode="lemma")])
    out = []
    for g in golden:
        hits = hyb.retrieve(g["question"], fetch_k)
        out.append({"id": g["id"], "question": g["question"],
                    "gold": [f"{x['doc_id']}:{x['clause_id']}" for x in g["gold"]],
                    "cands": [{"chunk_id": h.chunk.chunk_id, "text": h.chunk.text} for h in hits]})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False), "utf-8")
    return out


def load_candidates(path: Path = CAND_PATH) -> list[dict]:
    return json.loads(path.read_text("utf-8")) if path.exists() else build_candidates(path)


def score_all(cands: list[dict], score_fn: ScoreFn) -> list[np.ndarray]:
    return [np.asarray(score_fn(c["question"], [x["text"] for x in c["cands"]]), dtype=np.float32) for c in cands]


def rank_metrics(cands: list[dict], scores: list[np.ndarray] | None,
                 ref: list[np.ndarray] | None = None) -> dict[str, float]:
    """scores=None — исходный порядок гибрида (без реранкера)."""
    from scipy.stats import kendalltau

    from bimai.rag import retrieval_metrics

    ranked = []
    for i, c in enumerate(cands):
        ids = [x["chunk_id"] for x in c["cands"]]
        ranked.append(ids if scores is None else [ids[j] for j in np.argsort(-scores[i], kind="stable")])
    m = retrieval_metrics(ranked, [set(c["gold"]) for c in cands], ks=(1, 5))
    out = {"mrr": m["mrr"], "recall@1": m["recall@1"], "recall@5": m["recall@5"]}
    if scores is not None and ref is not None:
        out["top1_agree"] = float(np.mean([np.argmax(a) == np.argmax(b) for a, b in zip(scores, ref)]))
        out["kendall_tau"] = float(np.mean([kendalltau(a, b).statistic for a, b in zip(scores, ref)]))
        out["max_abs_diff"] = float(max(np.abs(a - b).max() for a, b in zip(scores, ref)))
    return out
