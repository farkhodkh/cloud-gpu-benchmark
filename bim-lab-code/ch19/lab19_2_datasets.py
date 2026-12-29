"""Лаб 19.2. Datasets: DatasetDict из выгрузки гл. 17, features и ClassLabel, map/filter, отпечатки и кэш,
streaming, save_to_disk, карточка датасета.

    python ch19/lab19_2_datasets.py
"""
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.hf import BASE_REVISION, PREPARED_DIR, RUNS, quiet  # noqa: E402
from bimai.hf.data import dataset_card, ensure_prepared, load_intents, load_manifest, tokenize  # noqa: E402
from bimai.hf.hub import fetch  # noqa: E402

OUT = RUNS / "intents-dataset"
CACHE = RUNS / "hf-datasets-cache"          # отдельный кэш лабы: видно, какие файлы появляются


def cache_files(ds) -> list[str]:
    return [Path(f["filename"]).name for f in ds.cache_files]


def main() -> None:
    quiet()
    from datasets import ClassLabel, Dataset, load_dataset, load_from_disk
    from transformers import AutoTokenizer

    shutil.rmtree(CACHE, ignore_errors=True)
    ensure_prepared()

    print("== 1. DatasetDict из Parquet (выгрузка гл. 17) ==")
    dsd = load_intents(cache_dir=str(CACHE))
    print(dsd)
    feats = dsd["train"].features
    print("features:", feats)
    lab = feats["label"]
    print(f"ClassLabel: {lab.num_classes} классов; int2str(2)={lab.int2str(2)!r}, str2int('out_of_scope')="
          f"{lab.str2int('out_of_scope')}")
    print("строка:", dsd["test"][0])
    print("Arrow-файлы в кэше:", cache_files(dsd["train"]))

    print("\n== 2. То же из JSONL: признаки приходится задавать самим ==")
    raw = load_dataset("json", data_files=str(PREPARED_DIR / "intents.jsonl"), split="train", cache_dir=str(CACHE))
    print("из JSON без схемы:", {k: str(v) for k, v in raw.features.items()})
    raw = raw.cast_column("intent", ClassLabel(names=lab.names))
    print("после cast_column:", raw.features["intent"])
    test_only = raw.filter(lambda r: r["split"] == "test")
    print(f"filter(split == test): {test_only.num_rows} строк; источники {dict(Counter(test_only['source']))}")

    print("\n== 3. train_test_split со стратификацией по ClassLabel ==")
    parts = dsd["train"].train_test_split(test_size=0.1, stratify_by_column="label", seed=19)
    for name, d in parts.items():
        c = Counter(d["label"])
        print(f"  {name:<5} {d.num_rows:>5}  доли классов: " +
              " ".join(f"{c[i] / d.num_rows:.2f}" for i in range(lab.num_classes)))
    print("  (в курсе так НЕ делаем: шаблонные фразы попали бы в обе части — утечка, гл. 17.4; "
          "сплиты берём из выгрузки)")

    print("\n== 4. map(batched) и отпечатки (fingerprint) ==")
    tok = AutoTokenizer.from_pretrained(fetch(), revision=BASE_REVISION)
    print("отпечаток train до map:", dsd["train"]._fingerprint)
    for attempt in (1, 2):
        t0 = time.perf_counter()
        tds = tokenize(dsd, tok, max_length=64)
        dt = time.perf_counter() - t0
        print(f"  попытка {attempt}: {dt * 1000:7.1f} мс, отпечаток {tds['train']._fingerprint}, "
              f"кэш-файлы {cache_files(tds['train'])[-1:]}")
    t0 = time.perf_counter()
    tok_dsd2 = tokenize(dsd, tok, max_length=32)
    from datasets.fingerprint import Hasher
    t1 = time.perf_counter()
    Hasher.hash(tok)
    t_hash = time.perf_counter() - t1
    print(f"  max_length=32:  {(time.perf_counter() - t0) * 1000:7.1f} мс, отпечаток {tok_dsd2['train']._fingerprint}"
          " — другой аргумент → другой отпечаток → пересчёт")
    print(f"  из них хэширование токенизатора (dill → xxhash) для отпечатка: {t_hash * 1000:.0f} мс на вызов")
    t0 = time.perf_counter()
    big = Dataset.from_dict({"text": list(dsd["train"]["text"]) * 20})
    big.map(lambda b: tok(b["text"], truncation=True, max_length=64), batched=False)
    t_single = time.perf_counter() - t0
    t0 = time.perf_counter()
    big.map(lambda b: tok(b["text"], truncation=True, max_length=64), batched=True, batch_size=1000)
    t_batch = time.perf_counter() - t0
    t0 = time.perf_counter()
    big.map(lambda b: tok(b["text"], truncation=True, max_length=64), batched=True, batch_size=1000, num_proc=4)
    t_proc = time.perf_counter() - t0
    print(f"  {big.num_rows} строк: по одной {t_single:.2f} с, batched {t_batch:.2f} с, "
          f"batched+num_proc=4 {t_proc:.2f} с (в памяти, без кэша)")
    print("колонки после токенизации:", tds["train"].column_names)
    lens = [len(x) for x in tds["train"]["input_ids"]]
    lens.sort()
    print(f"длина в токенах (train): медиана {lens[len(lens) // 2]}, p95 {lens[int(0.95 * len(lens))]}, макс {lens[-1]}"
          " → max_length=64 с запасом")

    print("\n== 5. Форматы: torch / numpy ==")
    tds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    x = tds["validation"][:2]
    print({k: (type(v).__name__, getattr(v, "dtype", None)) for k, v in x.items()})
    tds.reset_format()

    print("\n== 6. Streaming: IterableDataset без загрузки целиком ==")
    st = load_dataset("json", data_files=str(PREPARED_DIR / "intents.jsonl"), split="train", streaming=True)
    st = st.filter(lambda r: r["source"] == "hand").map(lambda r: {"n_chars": len(r["text"])})
    first = list(st.take(3))
    print(type(st).__name__, "→", [(r["intent"], r["n_chars"]) for r in first])

    print("\n== 7. save_to_disk / load_from_disk и карточка датасета ==")
    shutil.rmtree(OUT, ignore_errors=True)
    dsd.save_to_disk(str(OUT))
    back = load_from_disk(str(OUT))
    same = all(list(back[s]["text"]) == list(dsd[s]["text"]) and list(back[s]["label"]) == list(dsd[s]["label"])
               for s in dsd)
    print(f"сохранено в {OUT.relative_to(RUNS.parent.parent)}: {sorted(p.name for p in OUT.iterdir())}")
    print("загружено обратно, данные совпадают:", same, "| features совпадают:",
          back["train"].features == dsd["train"].features)
    card = dataset_card(dsd, OUT, load_manifest())
    text = card.read_text(encoding="utf-8")
    print(f"карточка {card.name}: {len(text.splitlines())} строк; YAML-шапка:")
    print("\n".join("  " + line for line in text.split("---")[1].strip().splitlines()[:12]))
    print("  …")
    print(f"размер кэша лабы: {sum(p.stat().st_size for p in CACHE.rglob('*') if p.is_file()) / 1e6:.1f} МБ "
          f"({sum(1 for p in CACHE.rglob('*.arrow'))} arrow-файлов)")


if __name__ == "__main__":
    main()
