# ch06/lab06_1_retrieval_eval.py
"""Лаба 06.1. Плотный поиск vs BM25 vs гибрид (RRF) vs гибрид + реранкер на 80 эталонных вопросах.

Метрики: recall@1, recall@5 (доля эталонных пунктов в top-k), MRR, задержка на вопрос.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai import GOLDEN_DIR  # noqa: E402
from bimai.chunking import chunk_by_clause  # noqa: E402
from bimai.corpus import load_clauses  # noqa: E402
from bimai.embed import E5Embedder  # noqa: E402
from bimai.rag import (Bm25Retriever, DenseRetriever, HybridRetriever, Reranker, RerankingRetriever,  # noqa: E402
                       retrieval_metrics)
from bimai.store import FaissStore  # noqa: E402

OUT = Path("runs/ch06")
OUT.mkdir(parents=True, exist_ok=True)

chunks = chunk_by_clause(load_clauses())
golden = [json.loads(line) for line in open(GOLDEN_DIR / "retrieval_qa.jsonl", encoding="utf-8")]
gold = [{f"{x['doc_id']}:{x['clause_id']}" for x in g["gold"]} for g in golden]

emb = E5Embedder()
dense = DenseRetriever(emb, FaissStore(emb.dim, "flat"), chunks)
bm25 = {m: Bm25Retriever(chunks, mode=m) for m in ("none", "stem", "lemma")}
reranker = Reranker()
systems = {
    "BM25 (без морфологии)": bm25["none"],
    "BM25 + стемминг": bm25["stem"],
    "BM25 + лемматизация": bm25["lemma"],
    "Dense E5-small": dense,
    "Гибрид RRF (dense+BM25 lemma)": HybridRetriever([dense, bm25["lemma"]]),
    "Dense + реранкер": RerankingRetriever(dense, reranker, fetch_k=20),
    "Гибрид + реранкер": RerankingRetriever(HybridRetriever([dense, bm25["lemma"]]), reranker, fetch_k=20),
}
for s in systems.values():                                 # прогрев: первая загрузка/компиляция не в замер
    s.retrieve("прогрев", 5)

rows, ranked_by = [], {}
print(f"{'система':32s} {'recall@1':>8s} {'recall@5':>8s} {'MRR':>6s} {'мс/вопрос':>10s}")
for name, r in systems.items():
    t0 = time.perf_counter()
    ranked = [[h.chunk.chunk_id for h in r.retrieve(g["question"], 10)] for g in golden]
    ms = (time.perf_counter() - t0) / len(golden) * 1000
    m = retrieval_metrics(ranked, gold, ks=(1, 5, 10))
    ranked_by[name] = ranked
    rows.append({"system": name, **m, "ms_per_query": ms})
    print(f"{name:32s} {m['recall@1']:8.3f} {m['recall@5']:8.3f} {m['mrr']:6.3f} {ms:10.1f}")

best = "Гибрид + реранкер"
print(f"\nПромахи «{best}» в top-1 (вопрос → эталон | что нашли):")
miss = [(g, r) for g, r, gs in zip(golden, ranked_by[best], gold) if r[0] not in gs]
for g, r in miss[:8]:
    print(f"  {g['id']} {g['question'][:60]:60s} → {[x['doc_id'] + ':' + x['clause_id'] for x in g['gold']]} | {r[:2]}")
print(f"  всего промахов в top-1: {len(miss)} из {len(golden)}")
only_bm25 = sum(1 for a, b, gs in zip(ranked_by["BM25 + лемматизация"], ranked_by["Dense E5-small"], gold)
                if a[0] in gs and b[0] not in gs)
only_dense = sum(1 for a, b, gs in zip(ranked_by["BM25 + лемматизация"], ranked_by["Dense E5-small"], gold)
                 if b[0] in gs and a[0] not in gs)
print(f"\ntop-1 верен только у BM25: {only_bm25}; только у dense: {only_dense} — поэтому гибрид помогает")
(OUT / "retrieval_eval.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"сохранено: {OUT / 'retrieval_eval.json'}")
