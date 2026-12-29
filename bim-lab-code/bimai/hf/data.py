"""Datasets: DatasetDict намерений из выгрузки гл. 17, токенизация через map, карточка датасета.

    dsd = load_intents()                  # train / validation / test, label = ClassLabel(INTENTS)
    tok_dsd = tokenize(dsd, tokenizer)    # input_ids, attention_mask, labels; кэш по отпечатку (fingerprint)
"""
from __future__ import annotations

import json
from pathlib import Path

from bimai.hf import PREPARED_DIR

SPLITS = ("train", "validation", "test")


def ensure_prepared(prepared: Path = PREPARED_DIR) -> Path:
    """Если выгрузки гл. 17 нет — собираем её тем же кодом (bimai.ds.prepare, детерминированно, ~1 с)."""
    if not (prepared / "hf" / "data" / "train.parquet").exists():
        from bimai.ds.prepare import run
        run(prepared)
    return prepared


def load_intents(prepared: Path = PREPARED_DIR, cache_dir: str | None = None):
    """load_dataset("parquet") читает признаки (Features) из метаданных Parquet: label сразу ClassLabel с именами."""
    from datasets import load_dataset

    d = ensure_prepared(prepared) / "hf" / "data"
    return load_dataset("parquet", data_files={s: str(d / f"{s}.parquet") for s in SPLITS}, cache_dir=cache_dir)


def tokenize(dsd, tokenizer, max_length: int = 64, num_proc: int | None = None, keep: tuple[str, ...] = ()):
    """Батчевая токенизация. Паддинг НЕ делаем здесь: DataCollatorWithPadding добьёт до длины батча (динамический
    паддинг) — короткие запросы не тащат 64 нуля. label → labels: так его ждёт forward() моделей HF."""

    def enc(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    cols = [c for c in dsd["train"].column_names if c not in ("label", *keep)]
    out = dsd.map(enc, batched=True, batch_size=1000, num_proc=num_proc, remove_columns=cols,
                  desc="tokenize" if num_proc else None)
    return out.rename_column("label", "labels")


def dataset_card(dsd, out_dir: Path, manifest: dict | None = None) -> Path:
    """README.md датасета: YAML-метаданные (DatasetCardData) + описание. Хранится рядом с данными и едет на Hub."""
    from huggingface_hub import DatasetCard, DatasetCardData

    names = dsd["train"].features["label"].names
    n = {s: dsd[s].num_rows for s in dsd}
    data = DatasetCardData(
        language="ru", license="mit", task_categories=["text-classification"], task_ids=["intent-classification"],
        pretty_name="NormaBIM intents", size_categories="1K<n<10K",
        annotations_creators=["machine-generated", "expert-generated"], source_datasets=["original"],
        configs=[{"config_name": "default",
                  "data_files": [{"split": s, "path": f"data/{s}-*"} for s in dsd]}],
    )
    counts = {s: dsd[s].to_pandas()["label"].map(lambda i: names[i]).value_counts().to_dict() for s in dsd}
    rows = "\n".join(f"| {c} | " + " | ".join(str(counts[s].get(c, 0)) for s in dsd) + " |" for c in names)
    sha = (manifest or {}).get("files", {}).get("intents.jsonl", {}).get("sha256", "—")
    body = f"""
# NormaBIM intents

Классификация запросов пользователя NormaBIM на {len(names)} намерений (гл. 17 курса). Язык — русский.

## Состав

| класс | {' | '.join(dsd)} |
|---|{'---|' * len(dsd)}
{rows}
| **всего** | {' | '.join(str(n[s]) for s in dsd)} |

## Как собран

- train/validation — шаблоны со слотами и шумом (`source=template`) и строки эталонов курса (`source=corpus`);
- test — только `hand` (написано вручную, другие формулировки) и `corpus`; шаблонов в test нет;
- дубли и почти-дубли между сплитами запрещены (Жаккар по 3-граммам символов), проверка — `bimai.ds.validate`;
- воспроизводимость: `python -m bimai.ds.prepare --out runs/ch17/prepared`, sha256 intents.jsonl `{sha[:16]}…`.

## Ограничения

- Синтетика: train собран из шаблонов, живые формулировки встречаются только в test. Оценка на test — честная,
  но маленькая ({n.get('test', 0)} строк): разница в 1–2 пункта macro-F1 между моделями — в пределах шума.
- Домен — учебный корпус норм UN-01…UN-09, не действующие СП/ГОСТ.
- Персональных данных нет.
"""
    card = DatasetCard(f"---\n{data.to_yaml()}\n---\n{body}")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "README.md"
    card.save(path)
    return path


def load_manifest(prepared: Path = PREPARED_DIR) -> dict:
    p = prepared / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
