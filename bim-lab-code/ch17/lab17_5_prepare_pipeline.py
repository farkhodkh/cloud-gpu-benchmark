# ch17/lab17_5_prepare_pipeline.py
"""Лаба 17.5. Воспроизводимый Data Preparation Pipeline: доказываем детерминизм, ловим испорченные данные,
читаем выгрузки из PyTorch (гл. 18) и Hugging Face datasets (гл. 19).

    python ch17/lab17_5_prepare_pipeline.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = Path("runs/ch17")


def run_cli(*args: str, hashseed: str = "0") -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONHASHSEED=hashseed, HF_DATASETS_OFFLINE="1")
    return subprocess.run([sys.executable, "-m", "bimai.ds.prepare", *args], cwd=ROOT, env=env,
                          capture_output=True, text=True)


def main() -> None:
    print("== 1. Два запуска с разным PYTHONHASHSEED → одинаковые байты ==")
    for name, hs in (("run_a", "1"), ("run_b", "4242")):
        r = run_cli("--out", str(OUT / name), hashseed=hs)
        assert r.returncode == 0, r.stderr
        print(f"[{name}] " + r.stdout.strip().splitlines()[-1])
    ma = json.loads((ROOT / OUT / "run_a" / "manifest.json").read_text(encoding="utf-8"))
    mb = json.loads((ROOT / OUT / "run_b" / "manifest.json").read_text(encoding="utf-8"))
    diff = [k for k in ma["files"] if ma["files"][k]["sha256"] != mb["files"][k]["sha256"]]
    print(f"файлов {len(ma['files'])}, различаются: {diff or 'нет'}; манифесты равны: {ma == mb}")
    for rel, meta in sorted(ma["files"].items()):
        print(f"  {rel:<32} {meta['bytes']:>8} Б  {meta['sha256'][:12]}")
    r = run_cli("--out", str(OUT / "run_seed18"), "--seed", "18")
    m18 = json.loads((ROOT / OUT / "run_seed18" / "manifest.json").read_text(encoding="utf-8"))
    print(f"seed=18: intents.jsonl {m18['files']['intents.jsonl']['sha256'][:12]} (другой seed — другие данные), "
          f"строк {m18['stats']['n']}")

    print("\n== 2. Что записано в манифест ==")
    print(json.dumps({k: ma[k] for k in ("seed", "near_dup_threshold", "versions", "build_log")}, ensure_ascii=False,
                     indent=1))

    print("\n== 3. Испорченные данные не проходят ==")
    r = run_cli("--out", str(OUT / "run_bad"), "--threshold", "0.3")
    reasons = [ln.strip() for ln in r.stderr.splitlines() if ln.strip().startswith("- ")]
    print(f"--threshold 0.3 (слишком строгий): код возврата {r.returncode}, причины: {reasons}")
    from bimai.ds.build import build_intents
    from bimai.ds.validate import DatasetError, validate_intents
    rows = build_intents()
    bad = [dict(r) for r in rows]
    t = next(r for r in bad if r["split"] == "test")
    j = next(i for i, r in enumerate(bad) if r["split"] == "train")
    bad[j] = dict(bad[j], text=t["text"].upper() + " !!")         # тест-фраза «протекла» в train
    bad[j + 1] = dict(bad[j + 1], split="dev")                     # опечатка в сплите
    try:
        validate_intents(bad)
    except DatasetError as e:
        print("валидатор остановил сборку:")
        for p in e.problems:
            print("  -", p[:110])

    print("\n== 4. Дрейф исходника: --check ==")
    r = run_cli("--check")
    print(f"код {r.returncode}: {r.stdout.strip()}")

    print("\n== 5. Выгрузка для PyTorch (гл. 18) ==")
    import torch
    from torch.utils.data import DataLoader, Dataset

    class IntentJsonl(Dataset):
        def __init__(self, path: Path):
            self.rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, i: int) -> tuple[str, int]:
            return self.rows[i]["text"], self.rows[i]["label"]

    ds = IntentJsonl(ROOT / OUT / "run_a" / "pytorch" / "train.jsonl")
    texts, labels = next(iter(DataLoader(ds, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(17))))
    lm = json.loads((ROOT / OUT / "run_a" / "pytorch" / "label_map.json").read_text(encoding="utf-8"))
    print(f"train: {len(ds)} примеров; батч: labels={labels.tolist()} → {[lm['id2label'][str(i)] for i in labels.tolist()]}")
    print(f"  первый текст: {texts[0]!r}")

    print("\n== 6. Выгрузка для Hugging Face datasets (гл. 19) ==")
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    from datasets import disable_progress_bars, load_dataset
    disable_progress_bars()
    dd = load_dataset(str(ROOT / OUT / "run_a" / "hf"))
    print({k: v.num_rows for k, v in dd.items()}, dd["train"].features["label"].names[:3], "…")
    print(dd["test"][0])


if __name__ == "__main__":
    main()
