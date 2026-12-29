"""Лаб 19.4 (доп.). Trainer против Accelerate на нескольких seed: разница между циклами против разброса seed.

    python ch19/lab19_4b_seeds.py --seeds 19 20 21      # ~3 мин на CPU M4 Pro
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.hf import RUNS, quiet  # noqa: E402
from bimai.hf.train import TrainConfig, evaluate_split, train_accelerate, train_trainer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[19, 20, 21])
    a = ap.parse_args()
    quiet()
    import numpy as np

    res: dict[str, list[float]] = {"trainer": [], "accelerate": []}
    for seed in a.seeds:
        cfg = TrainConfig(seed=seed)
        for loop in res:
            if loop == "trainer":
                m, tok, dsd, best = train_trainer(cfg, RUNS / f"seed-{seed}", log=lambda *_: None)
            else:
                m, tok, dsd, best = train_accelerate(cfg, log=lambda *_: None)
            t = evaluate_split(m, tok, dsd["test"])
            res[loop].append(t["macro_f1"])
            print(f"seed {seed:<3} {loop:<10} val {best['best_val_macro_f1']:.4f}  test macro-F1 {t['macro_f1']:.4f}")
    for loop, v in res.items():
        print(f"{loop:<10} test macro-F1 {np.mean(v):.4f} ± {np.std(v, ddof=1):.4f} (n={len(v)})")
    import shutil
    for seed in a.seeds:
        shutil.rmtree(RUNS / f"seed-{seed}-checkpoints", ignore_errors=True)


if __name__ == "__main__":
    main()
