"""Векторные хранилища (гл. 05). Все классы реализуют протокол `VectorStore` из interfaces.py:

    store.add(chunks, vectors)                       # векторы нормированы (косинус = скалярное произведение)
    store.search(query_vector, k, where={...})       # → list[Hit]

`where` — простой фильтр по метаданным, одинаковый для всех бэкендов:
    {"doc_id": "UN-02"}                    равенство
    {"doc_id": ["UN-02", "UN-03"]}         одно из значений
    {"doc_id": "UN-02", "based_on": "СП 20.13330"}   условия соединяются через И
Поля фильтра ищутся в Chunk.doc_id, Chunk.chunk_id и Chunk.meta.

Бэкенды:
- FaissStore     — библиотека в процессе: flat / hnsw / ivfflat / ivfpq / sq8 или строка index_factory;
                   фильтр — пост-фильтрация с over-fetch (по умолчанию) или пре-фильтр IDSelector;
- QdrantStore    — Qdrant: встроенный режим QdrantClient(":memory:") / путь на диске, или сервер по URL;
- WeaviateStore, PineconeStore — адаптеры к облачным сервисам; ключи только из переменных окружения,
                   без них — понятная ошибка StoreConfigError (в курсе не запускались).
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .schemas import Chunk, Hit

if sys.platform == "darwin":
    # macOS + pip: и faiss-cpu, и torch приносят СВОЮ копию libomp (OpenMP). Вторая копия при старте видит
    # первую и завершает процесс (OMP: Error #15). Переменная ниже разрешает дубликат, а FaissStore в процессе
    # с уже загруженным torch работает в один поток (две копии OpenMP с потоками падают с segfault).
    # Для больших бенчмарков FAISS считайте эмбеддинги в отдельном процессе (лаба 05.1).
    # На Linux/NVIDIA (conda, общий libgomp) этой проблемы нет.
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


class StoreConfigError(RuntimeError):
    """Хранилище не настроено (нет ключа, URL или пакета). Сообщение объясняет, что сделать."""


# ------------------------------------------------------------------ общие помощники


def chunk_field(chunk: Chunk, name: str) -> Any:
    if name in ("doc_id", "chunk_id", "text"):
        return getattr(chunk, name)
    if name == "clause_id":
        return chunk.clause_ids[0] if chunk.clause_ids else None
    return chunk.meta.get(name)


def matches(chunk: Chunk, where: dict[str, Any] | None) -> bool:
    """Проверка фильтра `where` для одного фрагмента (используется FAISS и тестами)."""
    if not where:
        return True
    for key, cond in where.items():
        val = chunk_field(chunk, key)
        allowed = cond if isinstance(cond, (list, tuple, set)) else [cond]
        if val not in allowed:
            return False
    return True


def _as_matrix(vectors: np.ndarray) -> np.ndarray:
    v = np.ascontiguousarray(np.asarray(vectors, dtype=np.float32))
    return v.reshape(1, -1) if v.ndim == 1 else v


# ------------------------------------------------------------------ FAISS

INDEX_PRESETS = {
    "flat": "Flat",            # точный перебор, эталон для recall
    "hnsw": "HNSW{M}",         # граф HNSW, параметры M / efConstruction / efSearch
    "ivfflat": "IVF{nlist},Flat",
    "ivfpq": "IVF{nlist},PQ{pq_m}x{nbits}",
    "sq8": "SQ8",              # скалярное квантование: 1 байт на компоненту
}


class FaissStore:
    """FAISS-индекс + список фрагментов. Метрика — скалярное произведение (векторы нормированы).

    index_type: "flat" | "hnsw" | "ivfflat" | "ivfpq" | "sq8" | любая строка faiss.index_factory
    (например "OPQ32,IVF256,PQ32" или "HNSW32,SQ8").
    filter_mode: "post" — искать k·overfetch кандидатов и отфильтровать (удваивая, пока не наберём k);
                 "pre"  — IDSelector: поиск сразу среди разрешённых id.
    """

    def __init__(self, dim: int, index_type: str = "flat", *, hnsw_m: int = 32, ef_construction: int = 200,
                 ef_search: int = 64, nlist: int | None = None, nprobe: int = 8, pq_m: int = 16,
                 nbits: int = 8, filter_mode: str = "post", overfetch: int = 4):
        import faiss

        if sys.platform == "darwin" and "torch" in sys.modules:
            faiss.omp_set_num_threads(1)
        self.faiss = faiss
        self.dim = dim
        self.index_type = index_type
        self.params = dict(hnsw_m=hnsw_m, ef_construction=ef_construction, ef_search=ef_search,
                           nlist=nlist, nprobe=nprobe, pq_m=pq_m, nbits=nbits)
        self.filter_mode = filter_mode
        self.overfetch = overfetch
        self.chunks: list[Chunk] = []
        self.index = None
        self._pending: list[np.ndarray] = []   # для обучаемых индексов (IVF/PQ) до первого train

    # ---- построение
    def _factory_string(self, n_train: int) -> str:
        p = self.params
        if self.index_type not in INDEX_PRESETS:
            return self.index_type
        nlist = p["nlist"] or max(1, min(4096, int(4 * math.sqrt(max(n_train, 1)))))
        nlist = min(nlist, max(1, n_train // 39))          # FAISS просит ≥ 39 точек на центроид
        nbits = min(p["nbits"], max(4, int(math.log2(max(n_train, 16))) - 2))   # маленький корпус → меньше бит
        pq_m = p["pq_m"]
        while self.dim % pq_m:                              # dim должен делиться на число подвекторов
            pq_m -= 1
        return INDEX_PRESETS[self.index_type].format(M=p["hnsw_m"], nlist=nlist, pq_m=pq_m, nbits=nbits)

    def _build(self, train: np.ndarray) -> None:
        faiss = self.faiss
        self.factory = self._factory_string(len(train))
        index = faiss.index_factory(self.dim, self.factory, faiss.METRIC_INNER_PRODUCT)
        hnsw = self._hnsw(index)
        if hnsw is not None:
            hnsw.efConstruction = self.params["ef_construction"]
            hnsw.efSearch = self.params["ef_search"]
        if not index.is_trained:
            index.train(train)
        ivf = faiss.try_extract_index_ivf(index) if "IVF" in self.factory else None
        if ivf is not None:
            ivf.nprobe = self.params["nprobe"]
        self.index = index

    def _hnsw(self, index):
        try:
            return self.faiss.downcast_index(index).hnsw
        except AttributeError:
            return None

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        v = _as_matrix(vectors)
        if len(chunks) != len(v):
            raise ValueError(f"chunks ({len(chunks)}) и vectors ({len(v)}) разной длины")
        if v.shape[1] != self.dim:
            raise ValueError(f"размерность {v.shape[1]} ≠ {self.dim}")
        if self.index is None:
            self._build(v)
        self.index.add(v)
        self.chunks.extend(chunks)

    def set_search_params(self, *, ef_search: int | None = None, nprobe: int | None = None) -> None:
        """Ручки скорость/точность после построения: efSearch для HNSW, nprobe для IVF."""
        if ef_search is not None:
            self.params["ef_search"] = ef_search
            if (h := self._hnsw(self.index)) is not None:
                h.efSearch = ef_search
        if nprobe is not None:
            self.params["nprobe"] = nprobe
            ivf = self.faiss.try_extract_index_ivf(self.index) if "IVF" in self.factory else None
            if ivf is not None:
                ivf.nprobe = nprobe

    # ---- поиск
    def _search_params(self, ids: np.ndarray | None):
        faiss = self.faiss
        if ids is None:
            return None
        sel = faiss.IDSelectorBatch(ids.astype("int64"))
        if "HNSW" in self.factory:
            return faiss.SearchParametersHNSW(sel=sel, efSearch=self.params["ef_search"])
        if "IVF" in self.factory:
            return faiss.SearchParametersIVF(sel=sel, nprobe=self.params["nprobe"])
        return faiss.SearchParameters(sel=sel)

    def _raw_search(self, q: np.ndarray, n: int, params=None) -> tuple[np.ndarray, np.ndarray]:
        n = min(n, self.index.ntotal)
        D, I = self.index.search(q, n, params=params) if params is not None else self.index.search(q, n)
        return D[0], I[0]

    def search(self, query_vector: np.ndarray, k: int, where: dict[str, Any] | None = None) -> list[Hit]:
        if self.index is None or self.index.ntotal == 0:
            return []
        q = _as_matrix(query_vector)
        if where and self.filter_mode == "pre":
            allowed = np.array([i for i, c in enumerate(self.chunks) if matches(c, where)], dtype="int64")
            if len(allowed) == 0:
                return []
            D, I = self._raw_search(q, k, self._search_params(allowed))
            return [Hit(chunk=self.chunks[i], score=float(d)) for d, i in zip(D, I) if i >= 0]
        n = k * self.overfetch if where else k
        while True:
            D, I = self._raw_search(q, n)
            hits = [Hit(chunk=self.chunks[i], score=float(d)) for d, i in zip(D, I)
                    if i >= 0 and matches(self.chunks[i], where)]
            if len(hits) >= k or n >= self.index.ntotal:
                return hits[:k]
            n *= 2                                          # не хватило — удваиваем over-fetch

    # ---- служебное
    @property
    def memory_bytes(self) -> int:
        """Размер сериализованного индекса (без текстов фрагментов)."""
        return int(self.faiss.serialize_index(self.index).nbytes) if self.index is not None else 0

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.faiss.write_index(self.index, str(path / "index.faiss"))
        meta = {"dim": self.dim, "index_type": self.index_type, "factory": self.factory, "params": self.params,
                "filter_mode": self.filter_mode, "overfetch": self.overfetch}
        (path / "store.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        with open(path / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(c.model_dump_json() + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "FaissStore":
        path = Path(path)
        meta = json.loads((path / "store.json").read_text(encoding="utf-8"))
        store = cls(meta["dim"], meta["index_type"], filter_mode=meta["filter_mode"],
                    overfetch=meta["overfetch"], **meta["params"])
        store.index = store.faiss.read_index(str(path / "index.faiss"))
        store.factory = meta["factory"]
        store.set_search_params(ef_search=meta["params"]["ef_search"], nprobe=meta["params"]["nprobe"])
        store.chunks = [Chunk.model_validate_json(line)
                        for line in (path / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line]
        return store


# ------------------------------------------------------------------ Qdrant


def _payload(chunk: Chunk) -> dict[str, Any]:
    p = {"chunk_id": chunk.chunk_id, "doc_id": chunk.doc_id, "clause_ids": chunk.clause_ids,
         "clause_id": chunk.clause_ids[0] if chunk.clause_ids else None, "text": chunk.text}
    p.update({k: v for k, v in chunk.meta.items() if k not in p})
    return p


def _chunk_from_payload(p: dict[str, Any]) -> Chunk:
    core = {"chunk_id", "doc_id", "clause_ids", "clause_id", "text"}
    return Chunk(chunk_id=p["chunk_id"], doc_id=p["doc_id"], clause_ids=list(p.get("clause_ids") or []),
                 text=p.get("text", ""), meta={k: v for k, v in p.items() if k not in core})


class QdrantStore:
    """Qdrant через qdrant-client.

    location=":memory:"           — встроенный режим в процессе (без сервера; удобно для тестов);
    location="runs/qdrant_local"  — встроенный режим с сохранением на диск;
    url="http://localhost:6333"   — сервер (docker run -p 6333:6333 qdrant/qdrant), api_key — для Qdrant Cloud.
    Фильтр `where` превращается в models.Filter(must=[FieldCondition(...)]) и применяется ВО ВРЕМЯ
    обхода графа HNSW (filterable HNSW), а не после.
    """

    def __init__(self, dim: int, collection: str = "norms", *, location: str | None = ":memory:",
                 url: str | None = None, api_key: str | None = None, recreate: bool = True,
                 hnsw_m: int = 16, ef_construct: int = 100, index_fields: Iterable[str] = ("doc_id", "based_on")):
        from qdrant_client import QdrantClient, models

        self.models = models
        self.dim = dim
        self.collection = collection
        api_key = api_key or os.environ.get("QDRANT_API_KEY")
        self.client = QdrantClient(url=url, api_key=api_key) if url else QdrantClient(location=location)
        self.mode = "server" if url else ("memory" if location == ":memory:" else "local-disk")
        exists = self.client.collection_exists(collection)
        if exists and recreate:
            self.client.delete_collection(collection)
        if recreate or not exists:
            self.client.create_collection(
                collection,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
                hnsw_config=models.HnswConfigDiff(m=hnsw_m, ef_construct=ef_construct),
            )
            if self.mode == "server":   # индекс по полю payload ускоряет фильтр; встроенному режиму не нужен
                for f in index_fields:
                    self.client.create_payload_index(collection, field_name=f,
                                                     field_schema=models.PayloadSchemaType.KEYWORD)
        self._next_id = self.client.count(collection).count

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        v = _as_matrix(vectors)
        points = [self.models.PointStruct(id=self._next_id + i, vector=v[i].tolist(), payload=_payload(c))
                  for i, c in enumerate(chunks)]
        for s in range(0, len(points), 256):
            self.client.upsert(self.collection, points=points[s:s + 256], wait=True)
        self._next_id += len(points)

    def _filter(self, where: dict[str, Any] | None):
        if not where:
            return None
        m = self.models
        must = []
        for key, cond in where.items():
            if isinstance(cond, (list, tuple, set)):
                must.append(m.FieldCondition(key=key, match=m.MatchAny(any=list(cond))))
            else:
                must.append(m.FieldCondition(key=key, match=m.MatchValue(value=cond)))
        return m.Filter(must=must)

    def search(self, query_vector: np.ndarray, k: int, where: dict[str, Any] | None = None) -> list[Hit]:
        res = self.client.query_points(self.collection, query=_as_matrix(query_vector)[0].tolist(), limit=k,
                                       query_filter=self._filter(where), with_payload=True)
        return [Hit(chunk=_chunk_from_payload(p.payload), score=float(p.score)) for p in res.points]

    def close(self) -> None:
        self.client.close()


# ------------------------------------------------------------------ облачные адаптеры (без ключей не работают)


def _require_env(*names: str, service: str) -> list[str]:
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        raise StoreConfigError(
            f"{service}: не заданы переменные окружения {', '.join(missing)}. "
            f"Задайте их (export {missing[0]}=...) или используйте FaissStore / QdrantStore локально.")
    return [os.environ[n] for n in names]


class WeaviateStore:
    """Weaviate (клиент v4: pip install weaviate-client). Нужны WEAVIATE_URL и WEAVIATE_API_KEY.
    Коллекция создаётся без векторизатора: векторы считаем сами (E5), как и для остальных бэкендов."""

    def __init__(self, dim: int, collection: str = "Norms"):
        url, key = _require_env("WEAVIATE_URL", "WEAVIATE_API_KEY", service="Weaviate")
        try:
            import weaviate
            from weaviate.classes.config import Configure, DataType, Property
            from weaviate.classes.init import Auth
        except ImportError as e:
            raise StoreConfigError("Weaviate: установите пакет weaviate-client") from e
        self.client = weaviate.connect_to_weaviate_cloud(cluster_url=url, auth_credentials=Auth.api_key(key))
        if not self.client.collections.exists(collection):
            self.client.collections.create(
                collection, vectorizer_config=Configure.Vectorizer.none(),
                properties=[Property(name=n, data_type=DataType.TEXT)
                            for n in ("chunk_id", "doc_id", "clause_id", "text", "based_on")])
        self.col = self.client.collections.get(collection)
        self.dim = dim

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        from weaviate.classes.data import DataObject

        v = _as_matrix(vectors)
        objs = [DataObject(properties={"chunk_id": c.chunk_id, "doc_id": c.doc_id,
                                       "clause_id": c.clause_ids[0] if c.clause_ids else "",
                                       "text": c.text, "based_on": c.meta.get("based_on", "")},
                           vector=v[i].tolist()) for i, c in enumerate(chunks)]
        self.col.data.insert_many(objs)

    def search(self, query_vector: np.ndarray, k: int, where: dict[str, Any] | None = None) -> list[Hit]:
        from weaviate.classes.query import Filter, MetadataQuery

        flt = None
        for key, cond in (where or {}).items():
            f = (Filter.by_property(key).contains_any(list(cond)) if isinstance(cond, (list, tuple, set))
                 else Filter.by_property(key).equal(cond))
            flt = f if flt is None else flt & f
        res = self.col.query.near_vector(near_vector=_as_matrix(query_vector)[0].tolist(), limit=k,
                                         filters=flt, return_metadata=MetadataQuery(distance=True))
        out = []
        for o in res.objects:
            p = o.properties
            out.append(Hit(chunk=Chunk(chunk_id=p["chunk_id"], doc_id=p["doc_id"], clause_ids=[p["clause_id"]],
                                       text=p["text"], meta={"based_on": p.get("based_on", "")}),
                           score=1.0 - float(o.metadata.distance or 0.0)))
        return out


class PineconeStore:
    """Pinecone (pip install pinecone). Нужны PINECONE_API_KEY и PINECONE_INDEX_HOST (индекс dim, metric=cosine
    создаётся заранее в консоли или через pc.create_index). Фильтр — синтаксис Mongo: {"doc_id": {"$eq": ...}}."""

    def __init__(self, dim: int, namespace: str = "norms"):
        key, host = _require_env("PINECONE_API_KEY", "PINECONE_INDEX_HOST", service="Pinecone")
        try:
            from pinecone import Pinecone
        except ImportError as e:
            raise StoreConfigError("Pinecone: установите пакет pinecone") from e
        self.index = Pinecone(api_key=key).Index(host=host)
        self.namespace = namespace
        self.dim = dim

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        v = _as_matrix(vectors)
        recs = [{"id": c.chunk_id, "values": v[i].tolist(),
                 "metadata": {"doc_id": c.doc_id, "clause_id": c.clause_ids[0] if c.clause_ids else "",
                              "text": c.text[:30000], "based_on": c.meta.get("based_on", "")}}
                for i, c in enumerate(chunks)]
        for s in range(0, len(recs), 100):
            self.index.upsert(vectors=recs[s:s + 100], namespace=self.namespace)

    def search(self, query_vector: np.ndarray, k: int, where: dict[str, Any] | None = None) -> list[Hit]:
        flt = {key: ({"$in": list(c)} if isinstance(c, (list, tuple, set)) else {"$eq": c})
               for key, c in (where or {}).items()} or None
        res = self.index.query(vector=_as_matrix(query_vector)[0].tolist(), top_k=k, filter=flt,
                               include_metadata=True, namespace=self.namespace)
        return [Hit(chunk=Chunk(chunk_id=m.id, doc_id=m.metadata["doc_id"], clause_ids=[m.metadata["clause_id"]],
                                text=m.metadata["text"], meta={"based_on": m.metadata.get("based_on", "")}),
                    score=float(m.score)) for m in res.matches]


def make_store(kind: str, dim: int, **kwargs: Any):
    """Фабрика: "faiss" | "qdrant" | "weaviate" | "pinecone". Верхний код меняет бэкенд одной строкой конфига."""
    kinds = {"faiss": FaissStore, "qdrant": QdrantStore, "weaviate": WeaviateStore, "pinecone": PineconeStore}
    if kind not in kinds:
        raise ValueError(f"неизвестное хранилище {kind!r}; доступны {sorted(kinds)}")
    return kinds[kind](dim, **kwargs)
