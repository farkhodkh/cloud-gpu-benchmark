"""INT8 для реранкера в ONNX Runtime: динамическая и статическая (QDQ) квантизация (гл. 21, лаба 21.2).

Две схемы:
- динамическая (quantize_dynamic): веса → int8 заранее; масштаб активаций считается на лету по каждому
  батчу. Калибровка не нужна. На CPU выигрыш даёт MatMulInteger; на GPU/TensorRT эта схема не подходит.
- статическая (quantize_static, формат QDQ): масштабы активаций считаются ЗАРАНЕЕ на калибровочных данных
  и записываются в граф парами QuantizeLinear → DequantizeLinear. Это «явная квантизация» — тот же формат
  понимает TensorRT (в TensorRT 11 — единственный путь к INT8/FP8; неявная калибровка удалена).

    p_dyn = quantize_dynamic_int8(fp32)                          # без данных
    reader = PairCalibrationReader(tok, calib_pairs(200))        # пары из корпуса, НЕ из эталона
    p_qdq = quantize_static_qdq(fp32, reader, method="minmax")
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterator

import numpy as np

from .export import encode_pairs


def _pre(fp32_path: Path) -> Path:
    """quant_pre_process: оптимизация графа + вывод форм — квантизатору нужны формы промежуточных тензоров.
    Символьный вывод форм пропускаем: с динамическими batch/seq он у трансформеров часто спотыкается."""
    from onnxruntime.quantization.shape_inference import quant_pre_process

    pre = fp32_path.with_name(fp32_path.stem + ".pre.onnx")
    if not pre.exists():
        quant_pre_process(str(fp32_path), str(pre), skip_symbolic_shape=True)
    return pre


def quantize_dynamic_int8(fp32_path: str | Path, *, op_types: list[str] | None = None, per_channel: bool = False,
                          suffix: str = "int8-dyn", force: bool = False) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    fp32_path = Path(fp32_path)
    out = fp32_path.with_name(fp32_path.name.replace("fp32", suffix))
    if out.exists() and not force:
        return out
    quantize_dynamic(str(_pre(fp32_path)), str(out), weight_type=QuantType.QInt8, per_channel=per_channel,
                     op_types_to_quantize=op_types)
    return out


def calib_pairs(n: int = 200, seed: int = 0) -> list[tuple[str, str]]:
    """Калибровочные пары из того же распределения, что и прод, но НЕ из эталона retrieval_qa:
    «вопрос» — текст проектного запроса (golden/requests.jsonl) или начало пункта, «документ» — случайный пункт.
    Калибровать на тестовом наборе — утечка: метрика после квантизации станет оптимистичной."""
    from bimai import GOLDEN_DIR
    from bimai.chunking import chunk_by_clause
    from bimai.corpus import load_clauses

    rnd = random.Random(seed)
    chunks = chunk_by_clause(load_clauses())
    reqs = [json.loads(x)["text"] for x in open(GOLDEN_DIR / "requests.jsonl", encoding="utf-8")]
    heads = [" ".join(c.text.split()[:8]) for c in chunks]
    pairs = []
    for _ in range(n):
        q = rnd.choice(reqs) if rnd.random() < 0.4 else rnd.choice(heads)
        pairs.append((q, rnd.choice(chunks).text))
    return pairs


class PairCalibrationReader:
    """CalibrationDataReader для ORT: отдаёт словари входов батчами. Длины разные — это хорошо:
    калибровка видит и короткие, и длинные последовательности (диапазоны активаций зависят от длины).
    pad_to — фиксированная длина: гистограммные калибраторы (entropy, percentile) в ORT складывают тензоры
    всех батчей в один массив и требуют одинаковых форм; minmax работает и с разными длинами."""

    def __init__(self, tok, pairs: list[tuple[str, str]], batch: int = 8, max_length: int = 512,
                 pad_to: int | None = None):
        kw = {"padding": "max_length", "pad_to": pad_to} if pad_to else {"max_length": max_length}
        self._batches = [encode_pairs(tok, [q for q, _ in pairs[i:i + batch]], [t for _, t in pairs[i:i + batch]],
                                      **kw) for i in range(0, len(pairs), batch)]
        self._it: Iterator | None = None

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._it is None:
            self._it = iter(self._batches)
        return next(self._it, None)

    def rewind(self) -> None:
        self._it = None

    def to_npz(self, path: str | Path) -> Path:
        """Те же данные одним файлом для NVIDIA ModelOpt (python -m modelopt.onnx.quantization
        --calibration_data calib.npz). Нужна одна длина — дополняем до максимальной."""
        L = max(b["input_ids"].shape[1] for b in self._batches)
        pad = {k: np.concatenate([np.pad(b[k], ((0, 0), (0, L - b[k].shape[1])), constant_values=(1 if k == "input_ids" else 0))
                                  for b in self._batches]) for k in ("input_ids", "attention_mask")}
        np.savez(path, **pad)
        return Path(path)


def quantize_static_qdq(fp32_path: str | Path, reader: PairCalibrationReader, *, method: str = "minmax",
                        op_types: list[str] | None = None, per_channel: bool = True, suffix: str | None = None,
                        force: bool = False, extra: dict | None = None) -> Path:
    """Статическая INT8 в формате QDQ. method: minmax | entropy | percentile.
    op_types по умолчанию — только MatMul (+ Gather эмбеддингов): Softmax, LayerNorm, GELU оставляем во float —
    у них широкий динамический диапазон, int8 там бьёт по качеству сильнее всего."""
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static

    fp32_path = Path(fp32_path)
    out = fp32_path.with_name(fp32_path.name.replace("fp32", suffix or f"int8-qdq-{method}"))
    if out.exists() and not force:
        return out
    cm = {"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy,
          "percentile": CalibrationMethod.Percentile}[method]
    reader.rewind()
    quantize_static(
        str(_pre(fp32_path)), str(out), reader,
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=op_types or ["MatMul", "Gather"],
        per_channel=per_channel,                     # отдельный масштаб на каждый выходной канал весов
        activation_type=QuantType.QInt8,             # симметричные int8 — формат, который берёт TensorRT
        weight_type=QuantType.QInt8,
        calibrate_method=cm,
        extra_options={"ActivationSymmetric": True, "WeightSymmetric": True,
                       "CalibMovingAverage": method == "minmax", **(extra or {})},
    )
    return out
