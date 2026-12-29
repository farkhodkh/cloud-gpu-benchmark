"""Подмена triton_python_backend_utils для запуска model.py Python backend БЕЗ Triton (гл. 20).

Зачем: логику Python backend (токенизатор) можно и нужно тестировать pytest-ом на ноутбуке — за секунды,
без контейнера на 28 ГБ. Мы повторяем ровно ту часть API, которой пользуется наш model.py:
Tensor, InferenceResponse, TritonError, get_input_tensor_by_name.

    model = load_python_model(REPO / "tokenizer_rerank")
    out = run_python_model(model, {"QUERY": [...], "DOC": [...]})       # → {"input_ids": ..., "attention_mask": ...}
"""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np


class Tensor:
    def __init__(self, name: str, data: np.ndarray):
        self._name, self._data = name, data

    def name(self) -> str:
        return self._name

    def as_numpy(self) -> np.ndarray:
        return self._data


class TritonError(Exception):
    def __init__(self, msg: str):
        super().__init__(msg)
        self._msg = msg

    def message(self) -> str:
        return self._msg


class InferenceResponse:
    def __init__(self, output_tensors=None, error: TritonError | None = None):
        self.output_tensors, self.error = output_tensors or [], error

    def has_error(self) -> bool:
        return self.error is not None


class InferenceRequest:
    def __init__(self, inputs: dict[str, np.ndarray]):
        self.inputs = [Tensor(k, v) for k, v in inputs.items()]


def get_input_tensor_by_name(request: InferenceRequest, name: str) -> Tensor | None:
    return next((t for t in request.inputs if t.name() == name), None)


def install() -> types.ModuleType:
    mod = types.ModuleType("triton_python_backend_utils")
    for obj in (Tensor, TritonError, InferenceResponse, InferenceRequest, get_input_tensor_by_name):
        setattr(mod, obj.__name__, obj)
    sys.modules["triton_python_backend_utils"] = mod
    return mod


def load_python_model(model_dir: Path, version: str = "1"):
    """Импортирует model_dir/1/model.py и вызывает initialize() с теми же args, что даёт Triton."""
    install()
    from .triton_repo import parse_config
    from google.protobuf import json_format

    cfg = json_format.MessageToDict(parse_config(model_dir / "config.pbtxt"), preserving_proto_field_name=True)
    spec = importlib.util.spec_from_file_location(f"tpm_{model_dir.name}", model_dir / version / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.TritonPythonModel()
    model.initialize({"model_config": json.dumps(cfg), "model_repository": str(model_dir),
                      "model_version": version, "model_name": model_dir.name})
    return model


def run_python_model(model, *batches: dict[str, list[str]]) -> list[dict[str, np.ndarray]]:
    """Каждый аргумент — один запрос (как от одного клиента). Строки → object-массивы bytes [B, 1]."""
    reqs = [InferenceRequest({k: np.array([s.encode() for s in v], dtype=object).reshape(-1, 1)
                              for k, v in b.items()}) for b in batches]
    out = []
    for r in model.execute(reqs):
        if r.has_error():
            raise RuntimeError(r.error.message())
        out.append({t.name(): t.as_numpy() for t in r.output_tensors})
    return out
