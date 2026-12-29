"""Шаги DVC-конвейера (dvc.yaml в корне bim-lab-code). Каждый шаг — отдельный процесс с явными входами и выходами:

    prepare   bimai/data/intents/intents.jsonl  → runs/ch22/dvc/prepared/   (Parquet-выгрузки + manifest.json)
    train     prepared + params.train           → runs/ch22/dvc/model/      (HF + safetensors), reports/train.json
    evaluate  model + prepared                  → reports/eval.json, reports/plots/*.csv
    export    model                             → runs/ch22/dvc/onnx/       (ONNX + токенизатор + эталон дрейфа),
                                                  reports/export.json

Пути заданы относительно корня репозитория (текущий каталог при `dvc repro`).
"""
from pathlib import Path

PREPARED = Path("runs/ch22/dvc/prepared")
MODEL_DIR = Path("runs/ch22/dvc/model")
ONNX_DIR = Path("runs/ch22/dvc/onnx")
REPORTS = Path("reports")
SOURCE = Path("bimai/data/intents/intents.jsonl")
