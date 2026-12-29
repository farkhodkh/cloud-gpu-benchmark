"""Экспорт cross-encoder реранкера в ONNX и проверка графа (гл. 21, лаба 21.1).

    model, tok = load_reranker()                              # PyTorch-эталон, eager-внимание
    path = export_reranker("runs/ch21/onnx")                  # dynamo=True, динамические batch и seq
    info = validate_onnx(path)                                # onnx.checker + shape inference + статистика
    diff = compare_with_torch(path, pairs)                    # max |Δlogit| и совпадение порядка

Реранкер — XLMRobertaForSequenceClassification (12 слоёв, hidden 384, 1 выход — логит релевантности).
У XLM-R нет token_type_ids, поэтому входов два: input_ids и attention_mask, оба int64 [batch, seq].
Выход — logits float32 [batch, 1]. Активация у sentence-transformers для этой модели — Identity:
ранжируем прямо по логиту, сигмоида монотонна и порядок не меняет.
"""
from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

RERANKER_ID = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
INPUTS = ("input_ids", "attention_mask")
OUTPUT = "logits"
DEFAULT_OPSET = 18          # поддерживают ORT 1.2x–1.3x, TensorRT 10/11 ONNX-парсер и ORT-бэкенд Triton


class _Logits(torch.nn.Module):
    """Обёртка: на выходе тензор, а не ModelOutput-словарь — граф ONNX получает ровно один выход."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def load_reranker(model_id: str = RERANKER_ID):
    """PyTorch-модель (в обёртке) и токенизатор. eager-внимание: явные MatMul + Softmax в графе —
    их одинаково понимают ORT и TensorRT, а слияние в fused attention они делают сами."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, attn_implementation="eager").eval()
    return _Logits(model).eval(), tok


def encode_pairs(tok, query: str | list[str], texts: list[str], *, max_length: int = 512,
                 padding: str | bool = "longest", pad_to: int | None = None) -> dict[str, np.ndarray]:
    """Пары (вопрос, пункт) → int64-тензоры для ONNX/TensorRT. padding="longest" — по самой длинной паре
    в батче (меньше работы); padding="max_length" + pad_to — фиксированная длина (нужна, когда сервер
    склеивает запросы разных клиентов в один батч: формы должны совпадать, см. гл. 20)."""
    queries = [query] * len(texts) if isinstance(query, str) else query
    kw: dict[str, Any] = {"padding": padding, "truncation": "only_second", "max_length": pad_to or max_length}
    enc = tok(queries, texts, return_tensors="np", **kw)
    return {k: enc[k].astype(np.int64) for k in INPUTS}


def export_reranker(out_dir: str | Path, model_id: str = RERANKER_ID, *, opset: int = DEFAULT_OPSET,
                    dynamo: bool = True, force: bool = False, report: bool = False) -> Path:
    """PyTorch → ONNX. dynamo=True: torch.export снимает граф (ExportedProgram), onnxscript переводит его
    в ONNX. Динамические оси задаются dynamic_shapes (Dim), а не устаревшим dynamic_axes.
    dynamo=False — старый TorchScript-экспортёр (оставлен для сравнения и как запасной путь)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"reranker.fp32{'' if dynamo else '.ts'}.onnx"
    if path.exists() and not force:
        return path
    model, tok = load_reranker(model_id)
    # пример входа: batch 2, разные длины пар → паддинг; форма-пример не должна совпадать с «особыми»
    # значениями 0/1, иначе torch.export специализирует ось как константу
    ex = tok(["снеговая нагрузка", "высота этажа"], ["Вес снегового покрова Sg …", "Высота этажа жилого здания …"],
             padding=True, return_tensors="pt")
    args = (ex["input_ids"], ex["attention_mask"])
    t0 = time.perf_counter()
    if dynamo:
        batch = torch.export.Dim("batch", min=1, max=1024)
        seq = torch.export.Dim("seq", min=2, max=512)
        prog = torch.onnx.export(
            model, args, dynamo=True, opset_version=opset,
            input_names=list(INPUTS), output_names=[OUTPUT],
            dynamic_shapes={"input_ids": {0: batch, 1: seq}, "attention_mask": {0: batch, 1: seq}},
            optimize=True,                    # свёртка констант и чистка графа силами onnxscript
            report=report, artifacts_dir=str(out),
        )
        prog.save(str(path))
    else:
        torch.onnx.export(
            model, args, str(path), dynamo=False, opset_version=opset,
            input_names=list(INPUTS), output_names=[OUTPUT],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                          OUTPUT: {0: "batch"}},
        )
    tok.save_pretrained(out)                  # токенизатор рядом с моделью: его возьмут ORT, Triton, TensorRT
    print(f"экспорт {'dynamo' if dynamo else 'torchscript'}: {time.perf_counter() - t0:.1f} с → {path}")
    return path


def validate_onnx(path: str | Path) -> dict[str, Any]:
    """Структурная проверка: onnx.checker (схема, типы, опсет), вывод форм, входы/выходы, частоты операторов."""
    import onnx

    path = Path(path)
    onnx.checker.check_model(str(path), full_check=True)       # full_check — заодно строгий shape inference
    model = onnx.shape_inference.infer_shapes(onnx.load(str(path)), strict_mode=True)

    def _shape(vi) -> list[str | int]:
        return [d.dim_param or d.dim_value for d in vi.type.tensor_type.shape.dim]

    ops = Counter(n.op_type for n in model.graph.node)
    return {
        "file_mb": path.stat().st_size / 1e6,
        "ir_version": model.ir_version,
        "opsets": {o.domain or "ai.onnx": o.version for o in model.opset_import},
        "inputs": {i.name: _shape(i) for i in model.graph.input},
        "outputs": {o.name: _shape(o) for o in model.graph.output},
        "nodes": len(model.graph.node),
        "initializers": len(model.graph.initializer),
        "params_m": sum(int(np.prod(t.dims)) for t in model.graph.initializer) / 1e6,
        "top_ops": ops.most_common(12),
        "producer": f"{model.producer_name} {model.producer_version}",
    }


@torch.inference_mode()
def torch_logits(model: torch.nn.Module, feeds: dict[str, np.ndarray]) -> np.ndarray:
    return model(*(torch.from_numpy(feeds[k]) for k in INPUTS)).float().numpy()[:, 0]


def compare_with_torch(onnx_path: str | Path, pairs: list[tuple[str, str]], *, model=None, tok=None,
                       batch: int = 20, providers: list[str] | None = None) -> dict[str, float]:
    """Численная сверка ONNX Runtime ↔ PyTorch на одних и тех же входах.
    max_abs_diff — худшая разница логитов; rel — относительно разброса логитов (что важно для ранжирования);
    top1_agree / kendall_tau — совпадение порядка внутри групп по `batch` пар."""
    import onnxruntime as ort
    from scipy.stats import kendalltau

    if model is None or tok is None:
        model, tok = load_reranker()
    sess = ort.InferenceSession(str(onnx_path), providers=providers or ["CPUExecutionProvider"])
    a_all, b_all, top1, taus = [], [], [], []
    for i in range(0, len(pairs), batch):
        grp = pairs[i:i + batch]
        feeds = encode_pairs(tok, [q for q, _ in grp], [t for _, t in grp])
        a = torch_logits(model, feeds)
        b = sess.run([OUTPUT], feeds)[0][:, 0]
        a_all.append(a)
        b_all.append(b)
        top1.append(float(np.argmax(a) == np.argmax(b)))
        if len(grp) > 2:
            taus.append(kendalltau(a, b).statistic)
    a, b = np.concatenate(a_all), np.concatenate(b_all)
    return {"max_abs_diff": float(np.abs(a - b).max()), "mean_abs_diff": float(np.abs(a - b).mean()),
            "rel_diff": float(np.abs(a - b).max() / (a.max() - a.min() + 1e-9)),
            "top1_agree": float(np.mean(top1)), "kendall_tau": float(np.mean(taus)) if taus else 1.0}
