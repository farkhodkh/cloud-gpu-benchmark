# ch05/lab05_2_qdrant.py
"""Лаба 05.2. Qdrant: встроенный режим (":memory:") и сервер в Docker; фильтры по payload; гибрид в самой БД.

Сервер (если есть Docker):  docker run -d --name normabim-qdrant -p 6333:6333 -p 6334:6334 qdrant/qdrant
Без сервера лаба выполнит часть со встроенным режимом и сообщит, что сервер недоступен.
"""
import json
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx  # noqa: E402
import numpy as np  # noqa: E402
from qdrant_client import QdrantClient, models  # noqa: E402

from bimai import GOLDEN_DIR  # noqa: E402
from bimai.chunking import chunk_by_clause  # noqa: E402
from bimai.corpus import load_clauses  # noqa: E402
from bimai.embed import E5Embedder  # noqa: E402
from bimai.rag import tokenize_ru  # noqa: E402
from bimai.store import QdrantStore  # noqa: E402

URL = "http://localhost:6333"
chunks = chunk_by_clause(load_clauses())
golden = [json.loads(line) for line in open(GOLDEN_DIR / "retrieval_qa.jsonl", encoding="utf-8")]
emb = E5Embedder()
P = emb.encode([c.text for c in chunks], "passage")
Q = emb.encode([g["question"] for g in golden], "query")
gold = [{f"{x['doc_id']}:{x['clause_id']}" for x in g["gold"]} for g in golden]


def server_up() -> bool:
    try:
        return httpx.get(URL, timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


def evaluate(store, label: str) -> None:
    t0 = time.perf_counter()
    ids = [[h.chunk.chunk_id for h in store.search(q, 5)] for q in Q]
    lat = (time.perf_counter() - t0) / len(Q) * 1000
    hit1 = np.mean([i[0] in g for i, g in zip(ids, gold)])
    hit5 = np.mean([bool(set(i) & g) for i, g in zip(ids, gold)])
    print(f"{label:22s} hit@1={hit1:.3f} hit@5={hit5:.3f} задержка {lat:.2f} мс/запрос")


def show_filters(store) -> None:
    q = emb.encode(["коэффициент надёжности по нагрузке"], "query")[0]
    for where in (None, {"doc_id": "UN-04"}, {"doc_id": ["UN-03", "UN-05"]}, {"based_on": "СП 20.13330"}):
        hits = store.search(q, 3, where=where)
        print(f"  where={json.dumps(where, ensure_ascii=False):34s} → {[h.chunk.chunk_id for h in hits]}")


print("== 1. Встроенный режим QdrantClient(':memory:') — без сервера, в процессе Python")
t0 = time.perf_counter()
mem = QdrantStore(emb.dim, "norms", location=":memory:")
mem.add(chunks, P)
print(f"загрузка {len(chunks)} точек: {time.perf_counter() - t0:.2f} с")
evaluate(mem, "memory")
show_filters(mem)

if server_up():
    print(f"\n== 2. Сервер Qdrant {httpx.get(URL).json()['version']} в Docker ({URL})")
    t0 = time.perf_counter()
    srv = QdrantStore(emb.dim, "norms", url=URL)
    srv.add(chunks, P)
    print(f"загрузка {len(chunks)} точек: {time.perf_counter() - t0:.2f} с; "
          f"в коллекции {srv.client.count('norms').count}; индексы payload: "
          f"{sorted(srv.client.get_collection('norms').payload_schema)}")
    evaluate(srv, "server (REST)")
    show_filters(srv)
    same = all([h.chunk.chunk_id for h in mem.search(q, 5)] == [h.chunk.chunk_id for h in srv.search(q, 5)] for q in Q)
    print(f"top-5 встроенного режима и сервера совпадают на всех {len(Q)} вопросах: {same}")
else:
    print("\n== 2. Сервер Qdrant недоступен — запустите: docker run -d -p 6333:6333 qdrant/qdrant")

print("\n== 3. Гибрид внутри Qdrant: плотный вектор + разреженный (BM25-подобный), слияние RRF на сервере")


def sparse(text: str) -> models.SparseVector:
    tf = Counter(zlib.crc32(t.encode()) & 0x7FFFFFFF for t in tokenize_ru(text, "stem"))
    return models.SparseVector(indices=list(tf), values=[float(v) for v in tf.values()])


client = QdrantClient(url=URL) if server_up() else QdrantClient(location=":memory:")
if client.collection_exists("norms_hybrid"):
    client.delete_collection("norms_hybrid")
client.create_collection(
    "norms_hybrid",
    vectors_config={"dense": models.VectorParams(size=emb.dim, distance=models.Distance.COSINE)},
    sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},  # IDF считает сервер
)
client.upsert("norms_hybrid", points=[
    models.PointStruct(id=i, vector={"dense": P[i].tolist(), "bm25": sparse(c.text)},
                       payload={"chunk_id": c.chunk_id, "doc_id": c.doc_id}) for i, c in enumerate(chunks)])


def hybrid_ids(i: int, mode: str) -> list[str]:
    qd, qs = Q[i].tolist(), sparse(golden[i]["question"])
    if mode == "dense":
        res = client.query_points("norms_hybrid", query=qd, using="dense", limit=5)
    elif mode == "sparse":
        res = client.query_points("norms_hybrid", query=qs, using="bm25", limit=5)
    else:
        res = client.query_points("norms_hybrid", prefetch=[
            models.Prefetch(query=qd, using="dense", limit=30),
            models.Prefetch(query=qs, using="bm25", limit=30)],
            query=models.FusionQuery(fusion=models.Fusion.RRF), limit=5)
    return [p.payload["chunk_id"] for p in res.points]


for mode in ("dense", "sparse", "rrf"):
    ids = [hybrid_ids(i, mode) for i in range(len(Q))]
    print(f"  {mode:6s} hit@1={np.mean([i[0] in g for i, g in zip(ids, gold)]):.3f} "
          f"hit@5={np.mean([bool(set(i) & g) for i, g in zip(ids, gold)]):.3f}")
print(f"  (клиент: {'сервер' if server_up() else 'встроенный режим'})")
