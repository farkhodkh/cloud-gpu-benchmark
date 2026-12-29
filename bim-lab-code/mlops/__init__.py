"""MLOps для NormaBIM (гл. 22): DVC-конвейер, MLflow, барьеры качества, дрейф, сервис, развёртывание.

Подопытная модель — классификатор намерений гл. 19 (rubert-tiny2 → ONNX). Пакет лежит в корне bim-lab-code
рядом с `bimai/`: это «обвязка» жизненного цикла, а не логика продукта.

    mlops/stages/      шаги DVC-конвейера: prepare → train → evaluate → export (python -m mlops.stages.<шаг>)
    mlops/tracking.py  MLflow: запуски, реестр моделей, алиасы champion/challenger
    mlops/pyfunc_intent.py  модель MLflow «из кода»: ONNX + токенизатор, без PyTorch
    mlops/gate.py      барьер качества: пороги классификатора + барьер гл. 15
    mlops/behavior.py  поведенческие тесты (MFT / INV / DIR) и срезы
    mlops/drift.py     дрейф данных: PSI, KS, MMD, доменный классификатор
    mlops/deploy.py    выкатка/откат: алиас MLflow → версия Triton → маршрутизация сервиса
    mlops/service/     FastAPI-сервис намерений: Triton или ORT, метрики, трассы OpenTelemetry
    mlops/stack/       Compose: Triton, сервис, Prometheus, Alertmanager, Grafana, OTel Collector, Jaeger
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # bim-lab-code (корень ML-репозитория)
RUNS = ROOT / "runs" / "ch22"
MODEL_NAME = "normabim-intent-classifier"           # имя в MLflow Model Registry
TRITON_MODEL = "intent_classifier"                  # имя модели в репозитории Triton


def load_params(path: str | Path = "params.yaml") -> dict:
    """params.yaml — единый источник гиперпараметров: его читают DVC (`params:`) и сами шаги."""
    import yaml

    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = ROOT / p
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def write_json(path: str | Path, obj: dict) -> Path:
    """Детерминированная запись: sort_keys + фиксированный отступ → одинаковые данные = одинаковый хеш."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return p
