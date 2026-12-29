"""Инференс классификатора намерений на PyTorch (гл. 18 → Capstone).

Тот же интерфейс, что у маршрутизатора гл. 17 (`route`, `route_many` → RouteDecision), поэтому шлюз
Capstone может держать обе модели: sklearn — основная и быстрая, PyTorch — сравнение/запасная.

    r = TorchIntentRouter.load("runs/ch18/intent_transformer")
    r.route("Посчитай нагрузку на ленточный фундамент под стену 510 мм")

Каталог модели: model.safetensors (только веса — безопасно), vocab.json, config.json (архитектура и метки).
Обучение и инференс различаются: здесь model.eval() (dropout выключен), torch.inference_mode() (без графа),
батчи по длине — для скорости, без оптимизатора и GradScaler. Экспорт в ONNX/TensorRT — гл. 21.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from bimai.dl.data import PadCollator, Vocab
from bimai.dl.models import build_model
from bimai.ds.router import HANDLERS, RouteDecision


def save_model_dir(path: str | Path, model: torch.nn.Module, vocab: Vocab, arch: str, arch_kwargs: dict,
                   labels: list[str], max_len: int, metrics: dict | None = None) -> Path:
    from safetensors.torch import save_file

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in getattr(model, "module", model).state_dict().items()}
    save_file(state, str(path / "model.safetensors"))
    vocab.save(path / "vocab.json")
    (path / "config.json").write_text(json.dumps({"arch": arch, "arch_kwargs": arch_kwargs, "labels": labels,
                                                  "max_len": max_len, "metrics": metrics or {},
                                                  "torch_version": str(torch.__version__)}, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    return path


class TorchIntentRouter:
    def __init__(self, model: torch.nn.Module, vocab: Vocab, labels: list[str], max_len: int = 128,
                 threshold: float = 0.5, device: str = "cpu"):
        self.model = model.to(device).eval()
        self.vocab, self.labels, self.max_len = vocab, labels, max_len
        self.threshold, self.device = threshold, torch.device(device)
        self.collate = PadCollator(vocab.pad_id)

    @classmethod
    def load(cls, path: str | Path, threshold: float = 0.5, device: str = "cpu") -> TorchIntentRouter:
        from safetensors.torch import load_file

        path = Path(path)
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        vocab = Vocab.load(path / "vocab.json")
        model = build_model(cfg["arch"], len(vocab), len(cfg["labels"]), **cfg["arch_kwargs"])
        model.load_state_dict(load_file(str(path / "model.safetensors")))
        return cls(model, vocab, cfg["labels"], cfg["max_len"], threshold, device)

    @torch.inference_mode()
    def predict_proba(self, texts: list[str], batch_size: int = 64) -> torch.Tensor:
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))      # похожие длины → меньше паддинга
        out = torch.empty(len(texts), len(self.labels))
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            b = self.collate([{"input_ids": self.vocab.encode(texts[i], self.max_len), "labels": 0} for i in idx])
            logits = self.model(b["input_ids"].to(self.device), b["attention_mask"].to(self.device))
            out[idx] = logits.float().softmax(-1).cpu()
        return out

    def route_many(self, texts: list[str]) -> list[RouteDecision]:
        res = []
        for row in self.predict_proba(texts):
            k = int(row.argmax())
            intent, conf = self.labels[k], float(row[k])
            low = conf < self.threshold
            res.append(RouteDecision(intent, round(conf, 4), "llm_classify" if low else HANDLERS[intent], low))
        return res

    def route(self, text: str) -> RouteDecision:
        return self.route_many([text])[0]
