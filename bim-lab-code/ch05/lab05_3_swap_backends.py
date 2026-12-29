# ch05/lab05_3_swap_backends.py
"""Лаба 05.3. Один и тот же поиск через протокол VectorStore: меняем бэкенд — top-k не меняется.

DenseRetriever знает только два метода: store.add() и store.search(). Поэтому FAISS, Qdrant (встроенный и
сервер), Weaviate, Pinecone взаимозаменяемы одной строкой конфигурации (make_store).
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx  # noqa: E402

from bimai import GOLDEN_DIR  # noqa: E402
from bimai.chunking import chunk_by_clause  # noqa: E402
from bimai.corpus import load_clauses  # noqa: E402
from bimai.embed import E5Embedder  # noqa: E402
from bimai.interfaces import VectorStore  # noqa: E402
from bimai.rag import DenseRetriever, retrieval_metrics  # noqa: E402
from bimai.store import StoreConfigError, make_store  # noqa: E402

chunks = chunk_by_clause(load_clauses())
golden = [json.loads(line) for line in open(GOLDEN_DIR / "retrieval_qa.jsonl", encoding="utf-8")]
gold = [{f"{x['doc_id']}:{x['clause_id']}" for x in g["gold"]} for g in golden]
emb = E5Embedder()
P = emb.encode([c.text for c in chunks], "passage")       # считаем один раз, кладём во все хранилища

configs = {
    "faiss-flat": ("faiss", {"index_type": "flat"}),
    "faiss-hnsw": ("faiss", {"index_type": "hnsw", "ef_search": 128}),
    "qdrant-memory": ("qdrant", {"collection": "swap", "location": ":memory:"}),
}
try:
    httpx.get("http://localhost:6333", timeout=2)
    configs["qdrant-server"] = ("qdrant", {"collection": "swap", "url": "http://localhost:6333"})
except httpx.HTTPError:
    print("(сервер Qdrant не запущен — пропускаем qdrant-server)")
configs["weaviate"] = ("weaviate", {})
configs["pinecone"] = ("pinecone", {})

results: dict[str, list[list[str]]] = {}
for name, (kind, kw) in configs.items():
    try:
        store = make_store(kind, emb.dim, **kw)
    except StoreConfigError as e:
        print(f"{name:14s} пропущен: {e}")
        continue
    assert isinstance(store, VectorStore)
    store.add(chunks, P)
    retr = DenseRetriever(emb, store)                       # тот же код поиска для любого бэкенда
    t0 = time.perf_counter()
    ids = [[h.chunk.chunk_id for h in retr.retrieve(g["question"], 5)] for g in golden]
    dt = (time.perf_counter() - t0) / len(golden) * 1000
    results[name] = ids
    m = retrieval_metrics(ids, gold)
    print(f"{name:14s} recall@1={m['recall@1']:.3f} recall@5={m['recall@5']:.3f} MRR={m['mrr']:.3f} "
          f"({dt:.1f} мс/вопрос вместе с эмбеддингом)")

ref = results["faiss-flat"]
print("\nСовпадение top-5 с faiss-flat (порядок важен):")
for name, ids in results.items():
    same = sum(a == b for a, b in zip(ref, ids))
    same_set = sum(set(a) == set(b) for a, b in zip(ref, ids))
    print(f"  {name:14s} {same}/{len(ref)} списков совпали полностью, {same_set}/{len(ref)} — как множества")
with_filter = DenseRetriever(emb, make_store("qdrant", emb.dim, collection="f", location=":memory:"), chunks)
print("\nФильтр where={'doc_id': 'UN-03'} через тот же интерфейс:",
      [h.chunk.chunk_id for h in with_filter.retrieve("глубина заложения фундамента", 3, where={"doc_id": "UN-03"})])
