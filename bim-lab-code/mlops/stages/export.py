"""Шаг export: HF-модель → ONNX-пакет для сервиса и Triton + проверка паритета + эталон дрейфа.

    python -m mlops.stages.export

Пакет runs/ch22/dvc/onnx/ — ровно то, что уходит в продакшен (реестр MLflow, репозиторий Triton, образ сервиса):
    model.onnx               граф с динамическими осями (экспорт гл. 19: torch.onnx.export, dynamo)
    tokenizer.json, config.json, tokenizer_config.json
    serving.json             max_length и порядок меток — контракт между моделью и сервисом
    drift_reference.json     эталон признаков текста (train) для онлайн-PSI в сервисе
"""
from __future__ import annotations

import os
import shutil

import numpy as np

from bimai.hf import quiet
from mlops import load_params, write_json
from mlops.stages import MODEL_DIR, ONNX_DIR, PREPARED, REPORTS


def main() -> int:
    quiet()
    from bimai.ds.prepare import sha256_file
    from bimai.hf.data import load_intents
    from bimai.hf.infer import (
        IntentClassifierHF,
        IntentClassifierORT,
        export_onnx,
        load_labels,
    )
    from mlops.drift import build_reference

    p = load_params()
    ml = p["train"]["max_length"]
    if ONNX_DIR.exists():
        shutil.rmtree(ONNX_DIR)
    path = export_onnx(MODEL_DIR, ONNX_DIR, opset=p["export"]["opset"])
    dsd = load_intents(PREPARED)
    texts = list(dsd["test"]["text"])
    hf = IntentClassifierHF(MODEL_DIR, max_length=ml)
    ort = IntentClassifierORT(path, max_length=ml)
    a, b = hf.logits(texts), ort.logits(texts)
    delta = float(np.abs(a - b).max())
    agree = float((a.argmax(1) == b.argmax(1)).mean())
    labels = load_labels(ONNX_DIR)
    write_json(ONNX_DIR / "serving.json", {"max_length": ml, "labels": labels, "inputs": ["input_ids", "attention_mask"],
                                           "output": "logits", "opset": p["export"]["opset"]})
    # Эталон дрейфа — НЕ train: train собран из шаблонов, а живые запросы похожи на test (ручные + корпус).
    # Берём выборку, на которой подтверждено качество модели: «вот такой трафик модель обслуживает с F1 0.92».
    write_json(ONNX_DIR / "drift_reference.json", build_reference(texts))
    out = {"parity_max_abs_logit": float(f"{delta:.2e}"), "parity_argmax_agree": round(agree, 4),
           "parity_ok": bool(delta <= p["export"]["parity_atol"] and agree == 1.0),
           "onnx_mb": round(path.stat().st_size / 2**20, 1), "onnx_sha256": sha256_file(path)}
    write_json(REPORTS / "export.json", out)
    print(f"export: {path} {out['onnx_mb']} МБ, max|Δlogit| {delta:.1e}, argmax совпадает {agree:.1%}")
    if os.environ.get("MLFLOW_TRACKING_URI"):
        from mlops.tracking import log_bundle_to_run
        log_bundle_to_run(ONNX_DIR, out)
    return 0 if out["parity_ok"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
