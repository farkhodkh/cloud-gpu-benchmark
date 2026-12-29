"""Эмбеддер multilingual-e5-small в ONNX Runtime: экспорт, динамическая INT8-квантизация, протокол Embedder.

Пулинг (среднее по маске) и L2-нормировка зашиты прямо в ONNX-граф: на выходе сразу вектор
предложения, сервису не нужен PyTorch. Префиксы e5: «query: » для запросов, «passage: » для пунктов норм.

    path32 = export_e5("runs/ch11/onnx")                     # FP32
    path8 = quantize_int8(path32)                            # INT8: веса MatMul/Gather в int8
    emb = OnnxE5Embedder(path8)
    v = emb.encode(["снеговая нагрузка Казань"], kind="query")   # (1, 384), нормированы
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import torch

MODEL_ID = "intfloat/multilingual-e5-small"
PREFIX = {"query": "query: ", "passage": "passage: "}


class _Pooled(torch.nn.Module):
    """Обёртка: трансформер → mean pooling по attention_mask → L2-нормировка."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(h.dtype)
        emb = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return torch.nn.functional.normalize(emb, dim=-1)


def load_torch(model_id: str = MODEL_ID):
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    # eager-внимание: TorchScript-экспортёр трассирует его без сюрпризов
    model = AutoModel.from_pretrained(model_id, attn_implementation="eager").eval()
    return _Pooled(model).eval(), tok


def export_e5(out_dir: str | Path, model_id: str = MODEL_ID, opset: int = 17) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "e5-small.fp32.onnx"
    if path.exists():
        return path
    model, tok = load_torch(model_id)
    enc = tok(["query: пример", "passage: пример подлиннее"], padding=True, return_tensors="pt")
    torch.onnx.export(
        model, (enc["input_ids"], enc["attention_mask"]), str(path),
        dynamo=False,                       # TorchScript-экспортёр: не требует onnxscript, стабилен для BERT
        opset_version=opset,
        input_names=["input_ids", "attention_mask"], output_names=["embedding"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                      "embedding": {0: "batch"}},
    )
    tok.save_pretrained(out)
    return path


def quantize_int8(fp32_path: str | Path, *, per_channel: bool = False, op_types: list[str] | None = None,
                  suffix: str = "int8") -> Path:
    """Динамическая квантизация: веса → int8 заранее, активации квантуются на лету по батчу.
    op_types=None — все поддерживаемые узлы (MatMul, Gather эмбеддингов, ...); ["MatMul"] — только матумножения."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process

    fp32_path = Path(fp32_path)
    pre = fp32_path.with_suffix(".pre.onnx")
    out = fp32_path.with_name(fp32_path.name.replace("fp32", suffix))
    if out.exists():
        return out
    # оптимизация графа + ONNX shape inference; символьный вывод форм не справляется с Min(512, seq) — пропускаем
    quant_pre_process(str(fp32_path), str(pre), skip_symbolic_shape=True)
    quantize_dynamic(str(pre), str(out), weight_type=QuantType.QInt8, per_channel=per_channel,
                     op_types_to_quantize=op_types)
    pre.unlink(missing_ok=True)
    return out


class OnnxE5Embedder:
    """Реализация протокола Embedder (interfaces.py) на ONNX Runtime."""

    dim = 384

    def __init__(self, onnx_path: str | Path, tokenizer_dir: str | Path | None = None,
                 threads: int | None = None, max_length: int = 512):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            so.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        self.tok = AutoTokenizer.from_pretrained(str(tokenizer_dir or Path(onnx_path).parent))
        self.max_length = max_length

    def encode(self, texts: list[str], kind: Literal["query", "passage"]) -> np.ndarray:
        enc = self.tok([PREFIX[kind] + t for t in texts], padding=True, truncation=True,
                       max_length=self.max_length, return_tensors="np")
        feeds = {"input_ids": enc["input_ids"].astype(np.int64),
                 "attention_mask": enc["attention_mask"].astype(np.int64)}
        return self.session.run(None, feeds)[0]


class TorchE5Embedder:
    """Эталон на PyTorch с тем же пулингом — для сравнения скорости и косинусов."""

    dim = 384

    def __init__(self, model_id: str = MODEL_ID, device: str = "cpu", max_length: int = 512):
        self.model, self.tok = load_torch(model_id)
        self.model.to(device)
        self.device = device
        self.max_length = max_length

    @torch.inference_mode()
    def encode(self, texts: list[str], kind: Literal["query", "passage"]) -> np.ndarray:
        enc = self.tok([PREFIX[kind] + t for t in texts], padding=True, truncation=True,
                       max_length=self.max_length, return_tensors="pt").to(self.device)
        return self.model(enc["input_ids"], enc["attention_mask"]).float().cpu().numpy()
