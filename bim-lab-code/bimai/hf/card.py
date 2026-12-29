"""Model Card классификатора намерений: YAML-метаданные (model-index с результатами) + разделы по шаблону HF.

Карточка собирается ИЗ metrics.json, а не пишется руками: цифры в README всегда совпадают с прогоном.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from bimai.ds.schema import INTENTS
from bimai.hf import CH17_BASELINE_MACRO_F1

DATASET_ID = "normabim/intents"          # имя датасета на Hub (если опубликуете; в курсе — локальный)
MODEL_NAME = "normabim-intent-rubert-tiny2"


def card_data(cfg, metrics: dict):
    from huggingface_hub import EvalResult, ModelCardData

    def res(metric_type, name, value, split="test"):
        return EvalResult(task_type="text-classification", task_name="Intent classification",
                          dataset_type=DATASET_ID, dataset_name="NormaBIM intents", dataset_split=split,
                          metric_type=metric_type, metric_name=name, metric_value=round(float(value), 4))

    results = [res("f1", "macro-F1", metrics["test_macro_f1"]), res("accuracy", "accuracy", metrics["test_accuracy"])]
    if "best_val_macro_f1" in metrics:
        results.append(res("f1", "macro-F1 (validation)", metrics["best_val_macro_f1"], split="validation"))
    return ModelCardData(
        language="ru", license="mit", library_name="transformers", pipeline_tag="text-classification",
        base_model=cfg.model, datasets=[DATASET_ID], metrics=["f1", "accuracy"],
        tags=["normabim", "intent-classification", "bim", "construction"], model_name=MODEL_NAME,
        eval_results=results,
    )


def write_model_card(out: Path, cfg, metrics: dict, dsd=None, extra: dict | None = None) -> Path:
    from huggingface_hub import ModelCard

    data = card_data(cfg, metrics)
    n = {s: dsd[s].num_rows for s in dsd} if dsd is not None else {}
    per_source = ", ".join(f"{k.removeprefix('test_').removesuffix('_accuracy')} {v:.3f} "
                           f"(n={metrics.get(k.replace('_accuracy', '_n'), '?')})"
                           for k, v in metrics.items() if k.startswith("test_") and k.endswith("_accuracy")
                           and k != "test_accuracy")
    hp = asdict(cfg)
    hp_rows = "\n".join(f"| {k} | {hp[k]} |" for k in ("lr", "epochs", "batch_size", "grad_accum", "max_length",
                                                        "weight_decay", "warmup_ratio", "patience", "seed", "device",
                                                        "bf16"))
    body = f"""
# {MODEL_NAME}

Классификатор намерений запросов NormaBIM: дообученный `{cfg.model}` (ревизия `{(cfg.revision or 'main')[:12]}`)
на датасете намерений курса (гл. 17). Первый шаг конвейера: запрос → намерение → RAG по нормам, агенты или отказ.

## Классы

{', '.join(f'`{i}`' for i in INTENTS)} (порядок = label id, `config.json → id2label`).

## Результаты

| метрика | test | базовая линия гл. 17 (TF-IDF + LogReg) |
|---|---|---|
| macro-F1 | {metrics['test_macro_f1']:.4f} | {CH17_BASELINE_MACRO_F1} |
| accuracy | {metrics['test_accuracy']:.4f} | 0.874 |

Точность по источникам test: {per_source or '—'}. Лучший macro-F1 на validation: {metrics.get('best_val_macro_f1', float('nan')):.4f}.
Размеры сплитов: {n or '—'}. Цикл обучения: {(extra or {}).get('loop', 'trainer')}.

## Назначение (intended use)

- Маршрутизация запросов NormaBIM на русском языке до вызова LLM (гл. 16, 20–22).
- Решение принимается вместе с порогом уверенности: ниже порога запрос уходит в LLM-классификацию (гл. 17.4).

## Ограничения и риски

- Обучено на синтетике (шаблоны); живые формулировки есть только в test ({n.get('test', '?')} строк) — разница
  в 1–2 пункта между версиями модели в пределах шума.
- Только русский язык, только домен учебного корпуса норм UN-01…UN-09. На действующих СП/ГОСТ не проверялось.
- `out_of_scope` покрывает только встреченные типы «чужих» запросов; новые темы могут уйти в другие классы.
- Модель не проверяет нормы и не считает нагрузки — она только выбирает обработчик.

## Как загрузить

```python
from transformers import pipeline
clf = pipeline("text-classification", model="runs/ch19/intent-classifier")
clf("Проверь фундамент 2×2 м, N = 1500 кН, суглинок")
```

## Обучение

| параметр | значение |
|---|---|
{hp_rows}

Воспроизведение: `python -m bimai.hf.train` (гл. 19, лаба 19.4). Веса — `model.safetensors` (без pickle).
"""
    card = ModelCard(f"---\n{data.to_yaml()}\n---\n{body}")
    path = out / "README.md"
    card.save(path)
    return path
