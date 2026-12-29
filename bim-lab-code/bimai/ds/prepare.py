"""Воспроизводимый Data Preparation Pipeline NormaBIM (гл. 17, лаба 17.5).

    python -m bimai.ds.prepare --out runs/ch17/prepared              # собрать, проверить, выгрузить
    python -m bimai.ds.prepare --out runs/ch17/prepared --write-source  # + обновить bimai/data/intents/
    python -m bimai.ds.prepare --check                                # исходник в git совпадает со сборкой?

Шаги: build (шаблоны + корпус + ручной тест) → validate (схема, метки, размеры, дубли, утечки) →
write (JSONL + Parquet + выгрузки для PyTorch и HF datasets) → manifest.json (sha256 файлов, статистика,
версии библиотек, параметры). В манифесте НЕТ времени запуска: тогда одинаковый seed → байт в байт
одинаковый манифест, и это легко проверить в CI (гл. 22).

Выгрузки:
    intents.jsonl / intents.parquet       — полный датасет + label (целое, порядок INTENTS)
    clauses.parquet                       — пункты корпуса с признаками
    pytorch/{train,val,test}.jsonl        — {"text", "label"}; читает torch Dataset в гл. 18
    pytorch/label_map.json                — {"id2label", "label2id"}
    hf/data/{train,validation,test}.parquet + hf/README.md — load_dataset("parquet", ...) / load_dataset(hf_dir)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import sys
from pathlib import Path

import pandas as pd

from bimai import DATA_DIR
from bimai.ds.build import build_intents, write_jsonl
from bimai.ds.clauses import clauses_frame
from bimai.ds.dedup import NEAR_DUP_THRESHOLD
from bimai.ds.schema import ID2LABEL, INTENTS, LABEL2ID
from bimai.ds.validate import DatasetError, validate_intents

log = logging.getLogger("bimai.ds.prepare")
SOURCE_DIR = DATA_DIR / "intents"
HF_SPLIT = {"train": "train", "val": "validation", "test": "test"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def _versions() -> dict[str, str]:
    import numpy
    import pyarrow
    import sklearn
    out = {"python": platform.python_version(), "numpy": numpy.__version__, "pandas": pd.__version__,
           "pyarrow": pyarrow.__version__, "scikit-learn": sklearn.__version__}
    try:
        import datasets
        out["datasets"] = datasets.__version__
    except ImportError:
        pass
    return out


def to_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["id", "text", "intent", "split", "source"])
    df["label"] = df["intent"].map(LABEL2ID).astype("int8")
    for col in ("intent", "split", "source"):
        df[col] = df[col].astype("category")
    return df


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, engine="pyarrow", index=False, compression="zstd")


def export_pytorch(df: pd.DataFrame, out: Path) -> list[Path]:
    d = out / "pytorch"
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    for split in ("train", "val", "test"):
        p = d / f"{split}.jsonl"
        sub = df[df["split"] == split]
        write_jsonl([{"text": t, "label": int(lab)} for t, lab in zip(sub["text"], sub["label"])], p)
        paths.append(p)
    p = d / "label_map.json"
    p.write_text(json.dumps({"id2label": {str(k): v for k, v in ID2LABEL.items()}, "label2id": LABEL2ID},
                            ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return paths + [p]


def export_hf(df: pd.DataFrame, out: Path) -> list[Path]:
    """Parquet с метаданными признаков HF: label читается как ClassLabel с именами классов."""
    from datasets import ClassLabel, Dataset, Features, Value, disable_progress_bars

    disable_progress_bars()

    feats = Features({"id": Value("string"), "text": Value("string"), "label": ClassLabel(names=list(INTENTS)),
                      "source": Value("string")})
    d = out / "hf"
    paths = []
    for split, hf_name in HF_SPLIT.items():
        sub = df[df["split"] == split]
        ds = Dataset.from_dict({"id": sub["id"].tolist(), "text": sub["text"].tolist(),
                                "label": [int(x) for x in sub["label"]], "source": sub["source"].astype(str).tolist()},
                               features=feats)
        p = d / "data" / f"{hf_name}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        ds.to_parquet(str(p))
        paths.append(p)
    card = d / "README.md"
    card.write_text(
        "---\nconfigs:\n- config_name: default\n  data_files:\n"
        + "".join(f"  - split: {n}\n    path: data/{n}.parquet\n" for n in HF_SPLIT.values())
        + "language:\n- ru\ntask_categories:\n- text-classification\n---\n\n"
        "# NormaBIM intents\n\nДатасет намерений курса NormaBIM (гл. 17). Описание полей — "
        "bimai/data/intents/README.md.\n", encoding="utf-8")
    return paths + [card]


def run(out: Path, seed: int = 17, threshold: float = NEAR_DUP_THRESHOLD, write_source: bool = False) -> dict:
    blog: dict = {}
    log.info("build: seed=%d threshold=%.2f", seed, threshold)
    rows = build_intents(seed=seed, threshold=threshold, log=blog)
    log.info("validate: %d строк", len(rows))
    report = validate_intents(rows, threshold=threshold)          # DatasetError → ничего не пишем
    df = to_frame(rows)
    clauses = clauses_frame()

    out.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    write_jsonl(rows, out / "intents.jsonl"); files.append(out / "intents.jsonl")
    write_parquet(df, out / "intents.parquet"); files.append(out / "intents.parquet")
    write_parquet(clauses, out / "clauses.parquet"); files.append(out / "clauses.parquet")
    files += export_pytorch(df, out)
    files += export_hf(df, out)
    if write_source:
        write_jsonl(rows, SOURCE_DIR / "intents.jsonl")
        write_parquet(clauses, SOURCE_DIR / "clauses.parquet")
        log.info("исходники обновлены: %s", SOURCE_DIR)

    manifest = {
        "dataset": "normabim-intents", "seed": seed, "near_dup_threshold": threshold,
        "labels": list(INTENTS), "versions": _versions(),
        "build_log": {k: v for k, v in blog.items() if k != "groups"},
        "stats": {k: v for k, v in report.items() if k != "problems"},
        "clauses": {"n": len(clauses), "by_topic": clauses["topic"].value_counts().sort_index().to_dict()},
        "files": {str(p.relative_to(out)): {"sha256": sha256_file(p), "bytes": p.stat().st_size} for p in files},
    }
    mpath = out / "manifest.json"
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    manifest["manifest_sha256"] = sha256_file(mpath)
    return manifest


def check_source(seed: int = 17) -> bool:
    """Совпадает ли bimai/data/intents/intents.jsonl с тем, что собирает код (дрейф исходников)."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "intents.jsonl"
        write_jsonl(build_intents(seed=seed), p)
        return sha256_file(p) == sha256_file(SOURCE_DIR / "intents.jsonl")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NormaBIM: сборка и проверка датасета намерений")
    ap.add_argument("--out", type=Path, default=Path("runs/ch17/prepared"))
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--threshold", type=float, default=NEAR_DUP_THRESHOLD)
    ap.add_argument("--write-source", action="store_true", help="обновить bimai/data/intents/")
    ap.add_argument("--check", action="store_true", help="только сравнить исходник со сборкой")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    if a.check:
        ok = check_source(a.seed)
        print("исходник совпадает со сборкой" if ok else "ДРЕЙФ: intents.jsonl не совпадает со сборкой")
        return 0 if ok else 1
    try:
        m = run(a.out, a.seed, a.threshold, a.write_source)
    except DatasetError as e:
        log.error("%s", e)
        return 2
    st = m["stats"]
    print(f"строк {st['n']}: " + ", ".join(f"{k} {v}" for k, v in st["splits"].items()))
    print(f"{'класс':<24}" + "".join(f"{s:>7}" for s in ("train", "val", "test")))
    for i in INTENTS:
        print(f"{i:<24}" + "".join(f"{st['balance'][s]['counts'][i]:>7}" for s in ("train", "val", "test")))
    print(f"почти-дубли между сплитами: {st['near_dup_pairs']}; макс. Жаккар: {st['max_cross_split_jaccard']}")
    print(f"пунктов корпуса: {m['clauses']['n']}; файлов: {len(m['files'])}")
    print(f"intents.jsonl sha256 {m['files']['intents.jsonl']['sha256'][:16]}…")
    print(f"manifest.json sha256 {m['manifest_sha256'][:16]}…")
    return 0


if __name__ == "__main__":
    sys.exit(main())
