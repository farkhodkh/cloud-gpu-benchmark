"""Тесты векторных хранилищ (гл. 05): FAISS разных типов, фильтры, save/load, Qdrant, облачные адаптеры."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.interfaces import VectorStore  # noqa: E402
from bimai.schemas import Chunk  # noqa: E402
from bimai.store import (FaissStore, PineconeStore, QdrantStore, StoreConfigError, WeaviateStore,  # noqa: E402
                         make_store, matches)

DIM = 32


def _data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(12, DIM))
    x = centers[rng.integers(0, 12, n)] + 0.3 * rng.normal(size=(n, DIM))
    x = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
    docs = [f"UN-0{i % 3 + 1}" for i in range(n)]
    chunks = [Chunk(chunk_id=f"{d}:{i}", doc_id=d, clause_ids=[str(i)], text=f"t{i}",
                    meta={"based_on": "СП 20.13330" if d == "UN-02" else "другое"}) for i, d in enumerate(docs)]
    return chunks, x


@pytest.fixture(scope="module")
def data():
    return _data()


def _ids(hits):
    return [h.chunk.chunk_id for h in hits]


def test_protocol_and_matches(data):
    chunks, _ = data
    assert isinstance(FaissStore(DIM), VectorStore)
    assert matches(chunks[1], {"doc_id": "UN-02"}) and not matches(chunks[0], {"doc_id": "UN-02"})
    assert matches(chunks[1], {"doc_id": ["UN-02", "UN-03"], "based_on": "СП 20.13330"})


def test_flat_exact_self_match(data):
    chunks, x = data
    s = FaissStore(DIM, "flat")
    s.add(chunks, x)
    hits = s.search(x[5], 3)
    assert hits[0].chunk.chunk_id == chunks[5].chunk_id and hits[0].score == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("kind", ["hnsw", "ivfflat", "ivfpq", "sq8"])
def test_ann_recall_vs_flat(data, kind):
    chunks, x = data
    flat, ann = FaissStore(DIM, "flat"), FaissStore(DIM, kind, nprobe=16, pq_m=8)
    flat.add(chunks, x)
    ann.add(chunks, x)
    rec = np.mean([len(set(_ids(flat.search(q, 10))) & set(_ids(ann.search(q, 10)))) / 10 for q in x[:50]])
    assert rec >= (0.5 if kind == "ivfpq" else 0.9), (kind, rec)
    assert ann.memory_bytes > 0


@pytest.mark.parametrize("mode", ["post", "pre"])
def test_filter_modes(data, mode):
    chunks, x = data
    s = FaissStore(DIM, "hnsw", filter_mode=mode)
    s.add(chunks, x)
    hits = s.search(x[0], 10, where={"doc_id": "UN-03"})
    assert len(hits) == 10 and all(h.chunk.doc_id == "UN-03" for h in hits)
    assert s.search(x[0], 5, where={"doc_id": "UN-99"}) == []


def test_save_load_roundtrip(data, tmp_path):
    chunks, x = data
    s = FaissStore(DIM, "hnsw", ef_search=32)
    s.add(chunks, x)
    s.save(tmp_path / "idx")
    s2 = FaissStore.load(tmp_path / "idx")
    assert _ids(s.search(x[7], 5)) == _ids(s2.search(x[7], 5))
    assert s2.params["ef_search"] == 32 and len(s2.chunks) == len(chunks)


def test_qdrant_memory_matches_flat_and_filters(data):
    chunks, x = data
    flat, q = FaissStore(DIM, "flat"), QdrantStore(DIM, "t", location=":memory:")
    flat.add(chunks, x)
    q.add(chunks, x)
    assert isinstance(q, VectorStore)
    assert _ids(q.search(x[3], 5)) == _ids(flat.search(x[3], 5))
    hits = q.search(x[3], 5, where={"doc_id": ["UN-01", "UN-03"]})
    assert hits and all(h.chunk.doc_id in ("UN-01", "UN-03") for h in hits)
    hits = q.search(x[3], 5, where={"based_on": "СП 20.13330"})
    assert hits and all(h.chunk.doc_id == "UN-02" for h in hits)
    assert hits[0].chunk.meta["based_on"] == "СП 20.13330"
    q.close()


def test_cloud_adapters_need_env(monkeypatch):
    for v in ("WEAVIATE_URL", "WEAVIATE_API_KEY", "PINECONE_API_KEY", "PINECONE_INDEX_HOST"):
        monkeypatch.delenv(v, raising=False)
    with pytest.raises(StoreConfigError, match="WEAVIATE_URL"):
        WeaviateStore(DIM)
    with pytest.raises(StoreConfigError, match="PINECONE_API_KEY"):
        PineconeStore(DIM)
    with pytest.raises(ValueError):
        make_store("milvus", DIM)
    assert isinstance(make_store("faiss", DIM, index_type="flat"), FaissStore)
