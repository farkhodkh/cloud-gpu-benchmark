"""Тяжёлые ресурсы сервисов: ретривер (индекс корпуса норм) и LLM. Создаются один раз при старте.

Варианты ретривера (RETRIEVER):
- bm25         — BM25 с лемматизацией (pymorphy3); не нужен ни torch, ни векторная БД — образ маленький;
- bm25-none / bm25-stem — BM25 без морфологии / со стеммингом (для экспериментов и лабы 15.2);
- hybrid       — E5-small на PyTorch (sentence-transformers) + FAISS + BM25, слияние RRF (как в гл. 06);
- hybrid-onnx  — E5-small в ONNX Runtime (INT8, гл. 11) + Qdrant + BM25: плотный поиск без torch в образе;
- remote       — RemoteRetriever: поиск через HTTP у retrieval-сервиса (так работает design-сервис в compose).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Literal

import numpy as np

from bimai.chunking import chunk_by_clause
from bimai.corpus import load_clauses
from bimai.interfaces import Retriever
from bimai.schemas import Chunk, Hit

from .config import Settings

log = logging.getLogger("normabim.resources")


class OnnxE5Lite:
    """E5-small в ONNX Runtime без torch и transformers: токенизатор — библиотека `tokenizers` (tokenizer.json).
    Модель экспортирует лаба 11.3 (bimai/infer/onnx_embed.py): пулинг и L2-нормировка уже внутри графа."""

    dim = 384
    PREFIX = {"query": "query: ", "passage": "passage: "}

    def __init__(self, onnx_path: str | Path, *, max_length: int = 512, threads: int | None = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        path = Path(onnx_path)
        if not path.exists():
            raise FileNotFoundError(f"нет модели {path}: экспортируйте её лабой 11.3 и смонтируйте томом")
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(str(path.parent / "tokenizer.json"))
        self.tok.enable_truncation(max_length)
        pad = self.tok.token_to_id("<pad>")
        self.tok.enable_padding(pad_id=pad if pad is not None else 0, pad_token="<pad>")
        self.model_name = f"onnx:{path.name}"

    def encode(self, texts: list[str], kind: Literal["query", "passage"]) -> np.ndarray:
        out = []
        for s in range(0, len(texts), 32):
            enc = self.tok.encode_batch([self.PREFIX[kind] + t for t in texts[s:s + 32]])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            out.append(self.session.run(None, {"input_ids": ids, "attention_mask": mask})[0])
        return np.vstack(out).astype(np.float32)


class RemoteRetriever:
    """Протокол Retriever поверх HTTP: POST {base_url}/search. Конвейер не знает, что поиск в другом сервисе."""

    def __init__(self, base_url: str, *, timeout: float = 30.0, headers: dict[str, str] | None = None):
        import httpx

        self.client = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout)
        self.headers = headers or {}

    def retrieve(self, query: str, k: int = 5, where: dict[str, Any] | None = None) -> list[Hit]:
        from .observability import current_request_id

        h = dict(self.headers)
        if rid := current_request_id():
            h["X-Request-ID"] = rid                  # одна трасса через все сервисы
        r = self.client.post("/search", json={"query": query, "k": k, "where": where}, headers=h)
        r.raise_for_status()
        return [Hit.model_validate(x) for x in r.json()["hits"]]


def load_chunks() -> list[Chunk]:
    return chunk_by_clause(load_clauses())


def make_retriever(kind: str, *, chunks: list[Chunk] | None = None, settings: Settings | None = None,
                   cache_dir: str | Path = "runs/cache/emb") -> Retriever:
    from bimai.rag import Bm25Retriever, DenseRetriever, HybridRetriever

    settings = settings or Settings()
    if kind == "remote":
        url = settings.upstreams.get("retrieval")
        if not url:
            raise ValueError("RETRIEVER=remote: задайте RETRIEVAL_URL")
        return RemoteRetriever(url)
    chunks = chunks if chunks is not None else load_chunks()
    if kind.startswith("bm25"):
        mode = {"bm25": "lemma", "bm25-none": "none", "bm25-stem": "stem"}[kind]
        return Bm25Retriever(chunks, mode=mode)
    bm25 = Bm25Retriever(chunks, mode="lemma")
    if kind in ("hybrid", "dense"):
        from bimai.embed import CachedEmbedder, E5Embedder
        from bimai.store import FaissStore

        emb = CachedEmbedder(E5Embedder(), cache_dir)
        dense = DenseRetriever(emb, FaissStore(emb.dim, "flat"), chunks)
        return dense if kind == "dense" else HybridRetriever([dense, bm25])
    if kind == "hybrid-onnx":
        from bimai.embed import CachedEmbedder
        from bimai.store import QdrantStore

        if not settings.onnx_model_path:
            raise ValueError("RETRIEVER=hybrid-onnx: задайте ONNX_MODEL_PATH (e5-small.int8.onnx из лабы 11.3)")
        emb = CachedEmbedder(OnnxE5Lite(settings.onnx_model_path), cache_dir)
        store = QdrantStore(emb.dim, url=settings.qdrant_url or None)
        return HybridRetriever([DenseRetriever(emb, store, chunks), bm25])
    raise ValueError(f"неизвестный RETRIEVER={kind!r}")


def retriever_for(settings: Settings) -> tuple[Retriever, str]:
    """Ретривер по настройкам; если плотный поиск не поднялся (нет модели) — BM25 и предупреждение.
    → (ретривер, фактический вид)."""
    kind = settings.retriever
    if "retrieval" not in settings.services and settings.upstreams.get("retrieval"):
        kind = "remote"
    try:
        return make_retriever(kind, settings=settings), kind
    except (FileNotFoundError, ValueError, ImportError) as e:
        if kind == "bm25":
            raise
        log.warning("ретривер %s недоступен (%s) — работаем на BM25", kind, e)
        return make_retriever("bm25", settings=settings), "bm25 (fallback)"
