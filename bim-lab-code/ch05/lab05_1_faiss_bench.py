# ch05/lab05_1_faiss_bench.py
"""Лаба 05.1. Типы индексов FAISS: recall@10 относительно точного поиска, задержка, память.

Часть A — корпус норм (245 пунктов, E5-small, 384 измерения): на малом корпусе любой индекс почти точен.
Часть B — синтетика 200 000 × 384 (смесь гауссовых кластеров): здесь видны компромиссы ANN.
Эмбеддинги корпуса считаются в отдельном процессе (spawn): на macOS torch и faiss-cpu несут разные копии
OpenMP, и в одном процессе многопоточный FAISS падает (см. bimai/store.py).
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import faiss  # noqa: E402
import numpy as np  # noqa: E402

from bimai import GOLDEN_DIR  # noqa: E402
from bimai.chunking import chunk_by_clause  # noqa: E402
from bimai.corpus import load_clauses  # noqa: E402
from bimai.store import FaissStore  # noqa: E402

OUT = Path("runs/ch05")
OUT.mkdir(parents=True, exist_ok=True)


def embed_corpus_and_questions() -> tuple[np.ndarray, np.ndarray]:
    """Выполняется в дочернем процессе: только здесь загружается torch."""
    from bimai.embed import E5Embedder

    emb = E5Embedder()
    chunks = chunk_by_clause(load_clauses())
    qs = [json.loads(line)["question"] for line in open(GOLDEN_DIR / "retrieval_qa.jsonl", encoding="utf-8")]
    return emb.encode([c.text for c in chunks], "passage"), emb.encode(qs, "query")


def cached_embeddings() -> tuple[np.ndarray, np.ndarray]:
    p, q = OUT / "corpus_e5.npy", OUT / "questions_e5.npy"
    if not p.exists():
        with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as ex:
            P, Q = ex.submit(embed_corpus_and_questions).result()
        np.save(p, P)
        np.save(q, Q)
    return np.load(p), np.load(q)


def recall_at(I_true: np.ndarray, I: np.ndarray, k: int) -> float:
    return float(np.mean([len(set(a[:k]) & set(b[:k])) / k for a, b in zip(I_true, I)]))


def part_a() -> None:
    chunks = chunk_by_clause(load_clauses())
    P, Q = cached_embeddings()
    gold = [{f"{g['doc_id']}:{g['clause_id']}" for g in json.loads(line)["gold"]}
            for line in open(GOLDEN_DIR / "retrieval_qa.jsonl", encoding="utf-8")]
    print(f"== Часть A: корпус норм, {len(chunks)} фрагментов × {P.shape[1]}, {len(Q)} вопросов")
    flat = FaissStore(P.shape[1], "flat")
    flat.add(chunks, P)
    true_ids = [[h.chunk.chunk_id for h in flat.search(q, 10)] for q in Q]
    print(f"{'индекс':10s} {'фабрика':18s} {'recall@10 vs Flat':>18s} {'hit@5 (эталон)':>15s} {'память, КБ':>11s}")
    for kind in ["flat", "hnsw", "ivfflat", "ivfpq", "sq8"]:
        s = FaissStore(P.shape[1], kind, nprobe=4)
        s.add(chunks, P)
        ids = [[h.chunk.chunk_id for h in s.search(q, 10)] for q in Q]
        rec = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(true_ids, ids)])
        hit5 = np.mean([bool(set(i[:5]) & g) for i, g in zip(ids, gold)])
        print(f"{kind:10s} {s.factory:18s} {rec:18.3f} {hit5:15.3f} {s.memory_bytes / 1024:11.0f}")


def synthetic(n: int, nq: int, d: int = 384, latent: int = 64, n_clusters: int = 100, seed: int = 0):
    """Векторы с низкой внутренней размерностью, как у настоящих эмбеддингов: точка = смесь перекрывающихся
    кластеров в 64-мерном скрытом пространстве → случайная проекция в 384 измерения + шум → нормировка.
    (Хорошо разделённые кластеры дают нереалистично лёгкую задачу: любой ANN-индекс там почти точен.)"""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_clusters, latent))
    W = rng.normal(size=(latent, d)) / np.sqrt(latent)

    def sample(m: int) -> np.ndarray:
        z = centers[rng.integers(0, n_clusters, m)] + 2.0 * rng.normal(size=(m, latent))
        x = z @ W + 0.3 * rng.normal(size=(m, d))
        return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)

    return np.ascontiguousarray(sample(n)), np.ascontiguousarray(sample(nq))


def timed_search(index, Q: np.ndarray, k: int, n_lat: int = 300) -> tuple[np.ndarray, float]:
    faiss.omp_set_num_threads(12)
    _, I = index.search(Q, k)                       # пакетный поиск для recall
    faiss.omp_set_num_threads(1)                    # задержка — по одному запросу, один поток (как в сервисе)
    t0 = time.perf_counter()
    for q in Q[:n_lat]:
        index.search(q[None, :], k)
    lat = (time.perf_counter() - t0) / n_lat * 1000
    faiss.omp_set_num_threads(12)
    return I, lat


def part_b(n: int = 200_000, nq: int = 1000, k: int = 10) -> None:
    X, Q = synthetic(n, nq)
    d = X.shape[1]
    print(f"\n== Часть B: синтетика {n} × {d}, {nq} запросов, k = {k}")
    rows = []

    def run(name: str, index, train: bool = True, tune: dict | None = None, binary: bool = False) -> None:
        t0 = time.perf_counter()
        if binary:
            Xb = np.packbits(X > 0, axis=1)
            index.add(Xb)
        else:
            if train and not index.is_trained:
                index.train(X)
            index.add(X)
        build = time.perf_counter() - t0
        mem = faiss.serialize_index_binary(index).nbytes if binary else faiss.serialize_index(index).nbytes
        for label, setter in (tune or {"": None}).items():
            if setter:
                setter(index)
            if binary:                              # бинарный поиск по Хэммингу + пересчёт top-100 точно
                faiss.omp_set_num_threads(12)
                Qb = np.packbits(Q > 0, axis=1)
                _, cand = index.search(Qb, 100)
                I = np.array([c[np.argsort(-(X[c] @ q))[:k]] for c, q in zip(cand, Q)])
                faiss.omp_set_num_threads(1)
                t1 = time.perf_counter()
                for q, qb in zip(Q[:300], Qb[:300]):
                    _, c = index.search(qb[None, :], 100)
                    c = c[0]
                    c[np.argsort(-(X[c] @ q))[:k]]
                lat = (time.perf_counter() - t1) / 300 * 1000
                faiss.omp_set_num_threads(12)
            else:
                I, lat = timed_search(index, Q, k)
            rows.append((name + (f" {label}" if label else ""), recall_at(I_true, I, k), lat, mem / 2**20, build))
            print(f"  {rows[-1][0]:32s} recall@{k}={rows[-1][1]:.3f}  {lat:7.3f} мс  {mem / 2**20:7.1f} МБ  "
                  f"построение {build:5.1f} с", flush=True)

    flat = faiss.IndexFlatIP(d)
    flat.add(X)
    _, I_true = flat.search(Q, k)
    run("Flat (точный)", faiss.IndexFlatIP(d), train=False)
    hnsw = faiss.index_factory(d, "HNSW32", faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = 200
    run("HNSW32 efC=200", hnsw, tune={f"efSearch={e}": (lambda ix, e=e: setattr(ix.hnsw, "efSearch", e))
                                      for e in (16, 64, 256)})
    run("IVF1024,Flat", faiss.index_factory(d, "IVF1024,Flat", faiss.METRIC_INNER_PRODUCT),
        tune={f"nprobe={p}": (lambda ix, p=p: setattr(ix, "nprobe", p)) for p in (8, 32, 128)})
    run("IVF1024,PQ48 (48 байт)", faiss.index_factory(d, "IVF1024,PQ48", faiss.METRIC_INNER_PRODUCT),
        tune={"nprobe=32": lambda ix: setattr(ix, "nprobe", 32)})
    refine = faiss.index_factory(d, "IVF1024,PQ48,RFlat", faiss.METRIC_INNER_PRODUCT)
    run("IVF1024,PQ48 + пересчёт RFlat", refine,
        tune={"nprobe=32 k_factor=10": lambda ix: (setattr(faiss.extract_index_ivf(ix), "nprobe", 32),
                                                   setattr(faiss.downcast_index(ix), "k_factor", 10))})
    run("SQ8 (1 байт/компонента)", faiss.index_factory(d, "SQ8", faiss.METRIC_INNER_PRODUCT))
    run("HNSW32,SQ8", faiss.index_factory(d, "HNSW32,SQ8", faiss.METRIC_INNER_PRODUCT),
        tune={"efSearch=64": lambda ix: setattr(faiss.downcast_index(ix).hnsw, "efSearch", 64)})
    run("Binary (1 бит) + пересчёт top-100", faiss.IndexBinaryFlat(d), train=False, binary=True)
    with open(OUT / "faiss_bench.json", "w", encoding="utf-8") as f:
        json.dump([dict(zip(["index", "recall@10", "latency_ms", "memory_mb", "build_s"], r)) for r in rows], f,
                  ensure_ascii=False, indent=1)
    print(f"\nсохранено: {OUT / 'faiss_bench.json'}")


if __name__ == "__main__":
    t = time.time()
    part_a()
    part_b()
    print(f"всего {time.time() - t:.0f} с")
