"""ONNX Runtime для реранкера: сессии, провайдеры исполнения (EP), уровни оптимизации графа (гл. 21, лаба 21.2).

    sess = make_session("runs/ch21/onnx/reranker.fp32.onnx", ep="cpu", level="all", threads=8)
    rr = OrtReranker("runs/ch21/onnx/reranker.fp32.onnx", ep="coreml")
    best = RerankingRetriever(hybrid, rr)            # тот же интерфейс rerank(), что у bimai.rag.Reranker

Провайдер исполнения (Execution Provider, EP) — «драйвер» ORT под железо. ORT делит граф на подграфы:
каждый узел достаётся первому провайдеру из списка, который его умеет; остальное падает на CPU EP.
- CPUExecutionProvider — всегда есть (MLAS-ядра, AVX2/AVX-512/NEON);
- CoreMLExecutionProvider — Mac: CPU / GPU Apple / Neural Engine через Core ML;
- CUDAExecutionProvider — NVIDIA через cuBLAS/cuDNN (пакет onnxruntime-gpu);
- TensorrtExecutionProvider — NVIDIA: ORT отдаёт поддерживаемые подграфы в TensorRT и кэширует engine.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from .export import INPUTS, OUTPUT, encode_pairs

LEVELS = {"disable": "ORT_DISABLE_ALL", "basic": "ORT_ENABLE_BASIC", "extended": "ORT_ENABLE_EXTENDED",
          "all": "ORT_ENABLE_ALL"}


def provider_list(ep: str, *, cache_dir: str | Path = "runs/ch21/ep_cache", fp16: bool = False,
                  profile: dict[str, tuple[str, str, str]] | None = None) -> list[Any]:
    """Короткое имя → список провайдеров с опциями. CPU EP всегда последним: на него падают узлы,
    которые не взял ускоритель (это и есть «разбиение графа на подграфы»)."""
    cache_dir = str(Path(cache_dir).resolve())
    if ep == "cpu":
        return ["CPUExecutionProvider"]
    if ep in ("coreml", "coreml-cpu", "coreml-ane"):
        units = {"coreml": "ALL", "coreml-cpu": "CPUOnly", "coreml-ane": "CPUAndNeuralEngine"}[ep]
        return [("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": units,
                                             "ModelCacheDirectory": os.path.join(cache_dir, "coreml")}),
                "CPUExecutionProvider"]
    if ep == "cuda":
        return [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
    if ep == "trt":
        opts: dict[str, Any] = {"trt_fp16_enable": fp16, "trt_engine_cache_enable": True,
                                "trt_engine_cache_path": os.path.join(cache_dir, "trt"),
                                "trt_timing_cache_enable": True}
        if profile:                       # {"input_ids": ("1x16", "32x128", "64x512"), ...}: min, opt, max
            for i, key in enumerate(("trt_profile_min_shapes", "trt_profile_opt_shapes", "trt_profile_max_shapes")):
                opts[key] = ",".join(f"{name}:{shapes[i]}" for name, shapes in profile.items())
        return [("TensorrtExecutionProvider", opts), "CUDAExecutionProvider", "CPUExecutionProvider"]
    raise ValueError(f"неизвестный EP: {ep}")


def make_session(path: str | Path, *, ep: str = "cpu", level: str = "all", threads: int | None = None,
                 save_optimized: str | Path | None = None, profiling: bool = False, **ep_kw: Any):
    """InferenceSession с явными настройками.
    level: disable | basic (свёртка констант, удаление лишних узлов) | extended (+ слияния: Gelu, LayerNorm,
    Attention, SkipLayerNorm — для CPU/CUDA) | all (+ раскладки памяти NCHWc для CPU).
    save_optimized — записать граф после оптимизаций: в проде грузят его и не тратят время на старте."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = getattr(ort.GraphOptimizationLevel, LEVELS[level])
    if threads:
        so.intra_op_num_threads = threads          # потоки внутри одного оператора (MatMul делится на куски)
        so.inter_op_num_threads = 1                # граф энкодера последовательный — параллелить нечего
    if save_optimized:
        so.optimized_model_filepath = str(save_optimized)
    if profiling:
        so.enable_profiling = True                 # JSON-трасса chrome://tracing: время каждого узла
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), so, providers=provider_list(ep, **ep_kw))


def assigned_nodes(path: str | Path, ep: str, feeds: dict[str, np.ndarray] | None = None, **kw: Any) -> dict[str, int]:
    """Сколько узлов графа досталось каждому провайдеру (из профиля сессии). Показывает, взял ли
    ускоритель модель целиком или граф порезан на куски с копированием данных между ними."""
    import json

    sess = make_session(path, ep=ep, profiling=True, **kw)
    if feeds is None:                              # форма из модели; символьные оси → 2 × 16
        feeds = {i.name: np.ones([d if isinstance(d, int) else (2, 16)[j] for j, d in enumerate(i.shape)], np.int64)
                 for i in sess.get_inputs()}
    sess.run(None, feeds)
    prof = sess.end_profiling()
    counts: dict[str, int] = {}
    for ev in json.loads(Path(prof).read_text()):
        if ev.get("cat") == "Node" and ev["name"].endswith("_kernel_time"):
            p = ev.get("args", {}).get("provider", "?")
            counts[p] = counts.get(p, 0) + 1
    Path(prof).unlink(missing_ok=True)
    return counts


class OrtReranker:
    """Реранкер на ONNX Runtime с интерфейсом bimai.rag.Reranker (rerank(query, hits, top_k))."""

    def __init__(self, onnx_path: str | Path, tokenizer_dir: str | Path | None = None, *, ep: str = "cpu",
                 threads: int | None = None, max_length: int = 512, batch_size: int = 32, **kw: Any):
        from transformers import AutoTokenizer

        self.session = make_session(onnx_path, ep=ep, threads=threads, **kw)
        self.tok = AutoTokenizer.from_pretrained(str(tokenizer_dir or Path(onnx_path).parent))
        self.max_length, self.batch_size = max_length, batch_size
        self.model_name = f"ort:{Path(onnx_path).name}:{ep}"

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.batch_size):
            feeds = encode_pairs(self.tok, query, texts[i:i + self.batch_size], max_length=self.max_length)
            out.append(self.session.run([OUTPUT], feeds)[0][:, 0])
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)

    def rerank(self, query: str, hits: list, top_k: int | None = None) -> list:
        from bimai.schemas import Hit

        if not hits:
            return []
        scores = self.score(query, [h.chunk.text for h in hits])
        order = np.argsort(-scores)
        out = [Hit(chunk=hits[i].chunk, score=float(scores[i]), source="rerank") for i in order]
        return out[:top_k] if top_k else out
