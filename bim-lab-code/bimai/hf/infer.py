"""Инференс классификатора намерений: PyTorch (HF) и ONNX Runtime с одним интерфейсом.

    clf = IntentClassifierHF("runs/ch19/intent-classifier")
    clf.predict(["Что входит в раздел АР?"])        # [IntentPrediction(intent='documentation_request', confidence=0.99)]
    onnx_path = export_onnx("runs/ch19/intent-classifier", "runs/ch19/onnx")
    ort_clf = IntentClassifierORT(onnx_path)        # тот же predict(), без PyTorch на сервере

Этот модуль — контракт для гл. 20 (Triton), 21 (TensorRT), 22 (MLOps) и Capstone.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bimai.hf import CLASSIFIER_DIR


@dataclass(frozen=True)
class IntentPrediction:
    intent: str
    confidence: float


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def load_labels(model_dir: str | Path) -> list[str]:
    cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    return [cfg["id2label"][str(i)] for i in range(len(cfg["id2label"]))]


class _Base:
    labels: list[str]
    max_length: int = 64

    def logits(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - интерфейс
        raise NotImplementedError

    def predict(self, texts: list[str], batch_size: int = 64) -> list[IntentPrediction]:
        out: list[IntentPrediction] = []
        for i in range(0, len(texts), batch_size):
            p = softmax(self.logits(texts[i:i + batch_size]))
            out += [IntentPrediction(self.labels[j], float(p[k, j])) for k, j in enumerate(p.argmax(-1))]
        return out


class IntentClassifierHF(_Base):
    def __init__(self, model_dir: str | Path = CLASSIFIER_DIR, device: str = "cpu", max_length: int = 64):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(device).eval()
        self.device, self.max_length = device, max_length
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]

    def logits(self, texts: list[str]) -> np.ndarray:
        enc = self.tok(texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
        with self.torch.inference_mode():
            return self.model(input_ids=enc["input_ids"].to(self.device),
                              attention_mask=enc["attention_mask"].to(self.device)).logits.float().cpu().numpy()


class IntentClassifierORT(_Base):
    """ONNX Runtime + быстрый токенизатор (tokenizers, Rust): на сервере не нужен PyTorch."""

    def __init__(self, onnx_path: str | Path, tokenizer_dir: str | Path | None = None, threads: int | None = None,
                 providers: list[str] | None = None, max_length: int = 64):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            so.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(onnx_path), so, providers=providers or ["CPUExecutionProvider"])
        tdir = Path(tokenizer_dir or Path(onnx_path).parent)
        self.tok = AutoTokenizer.from_pretrained(str(tdir))
        self.labels = load_labels(tdir)
        self.max_length = max_length

    def logits(self, texts: list[str]) -> np.ndarray:
        enc = self.tok(texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="np")
        return self.session.run(["logits"], {"input_ids": enc["input_ids"].astype(np.int64),
                                             "attention_mask": enc["attention_mask"].astype(np.int64)})[0]


def export_onnx(model_dir: str | Path = CLASSIFIER_DIR, out_dir: str | Path | None = None, opset: int = 18,
                dynamo: bool = True) -> Path:
    """torch.onnx.export: в PyTorch 2.9+ по умолчанию dynamo=True (torch.export → ONNX через onnxscript).
    Вход: input_ids, attention_mask [batch, seq] (оси динамические); выход: logits [batch, num_labels].
    Рядом кладём токенизатор и config.json — ORT-классификатору (и Triton в гл. 20) нужны метки и словарь."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = Path(model_dir)
    out = Path(out_dir or model_dir.parent / "onnx")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "model.onnx"
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    # eager-внимание: SDPA тоже экспортируется, но eager даёт самый переносимый граф (TensorRT, старые ORT)
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), attn_implementation="eager").eval()

    class Logits(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    enc = tok(["пример запроса", "запрос подлиннее про фундамент и нагрузки"], padding=True, return_tensors="pt")
    args = (enc["input_ids"], enc["attention_mask"])
    kw = dict(input_names=["input_ids", "attention_mask"], output_names=["logits"], opset_version=opset)
    if dynamo:
        batch, seq = torch.export.Dim("batch", min=1, max=1024), torch.export.Dim("seq", min=2, max=512)
        torch.onnx.export(Logits(model), args, str(path), dynamo=True, external_data=False,
                          dynamic_shapes={"input_ids": {0: batch, 1: seq}, "attention_mask": {0: batch, 1: seq}},
                          **kw)
    else:   # старый TorchScript-экспортёр (как в лабе 11.3): устарел, но иногда нужен для совместимости
        torch.onnx.export(Logits(model), args, str(path), dynamo=False,
                          dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                                        "logits": {0: "batch"}}, **kw)
    tok.save_pretrained(out)
    model.config.save_pretrained(out)
    return path


def quantize_dynamic_int8(fp32_path: str | Path, op_types: tuple[str, ...] = ("MatMul",), suffix: str = "int8") -> Path:
    """Динамическая INT8-квантизация ONNX Runtime (подробно — лаба 11.3): веса → int8, активации на лету.
    op_types=("MatMul",) — только матумножения; ("MatMul", "Gather") — ещё и таблица эмбеддингов (у rubert-tiny2
    это 26 из 29 млн параметров: словарь 83 828 × 312)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process

    fp32_path = Path(fp32_path)
    pre = fp32_path.with_name("model.pre.onnx")
    out = fp32_path.with_name(f"model.{suffix}.onnx")
    quant_pre_process(str(fp32_path), str(pre), skip_symbolic_shape=True)
    quantize_dynamic(str(pre), str(out), weight_type=QuantType.QInt8, op_types_to_quantize=list(op_types))
    pre.unlink(missing_ok=True)
    return out


class IntentRouterHF:
    """Тот же интерфейс, что у IntentRouter гл. 17 (route / route_many → RouteDecision), но на модели гл. 19.
    Ниже порога уверенности — запасной путь LLM-классификации (гл. 09). Порог для дообученной модели нужно
    подбирать заново: трансформер уверен сильнее TF-IDF (см. лабу 19.5 и мини-проект)."""

    def __init__(self, clf: _Base, threshold: float = 0.5):
        self.clf, self.threshold = clf, threshold

    def route_many(self, texts: list[str]):
        from bimai.ds.router import HANDLERS, RouteDecision

        out = []
        for p in self.clf.predict(texts):
            low = p.confidence < self.threshold
            out.append(RouteDecision(p.intent, round(p.confidence, 4), "llm_classify" if low else HANDLERS[p.intent], low))
        return out

    def route(self, text: str):
        return self.route_many([text])[0]
