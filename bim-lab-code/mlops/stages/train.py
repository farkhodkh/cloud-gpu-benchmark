"""Шаг train: тот же рецепт, что `python -m bimai.hf.train` (гл. 19), но данные и гиперпараметры — из конвейера.

    python -m mlops.stages.train                      # params.yaml → runs/ch22/dvc/model + reports/train.json
    MLFLOW_TRACKING_URI=http://127.0.0.1:5055 python -m mlops.stages.train   # + запуск в MLflow

MLflow здесь — побочный канал: без переменной MLFLOW_TRACKING_URI шаг ничего не логирует и работает так же.
Поэтому конвейер воспроизводим и без сервера трекинга, а сервер не становится зависимостью обучения.
"""
from __future__ import annotations

import functools
import os
import re
import shutil
import time

from bimai.hf import quiet
from mlops import load_params, write_json
from mlops.stages import MODEL_DIR, PREPARED, REPORTS

EPOCH_RE = re.compile(r"эпоха (\d+): train loss ([\d.]+)\s+val loss ([\d.]+)\s+val macro-F1 ([\d.]+)\s+acc ([\d.]+)")
RUN_ID_FILE = MODEL_DIR.parent / "mlflow_run_id.txt"     # не выход DVC: служебный файл для шагов evaluate/export


def make_config(p: dict):
    from bimai.hf.train import TrainConfig

    # явные приведения типов: `dvc exp run -S train.lr=5e-5` даст СТРОКУ (YAML 1.1 читает 5e-5 без точки как текст)
    return TrainConfig(model=str(p["model"]), revision=str(p["revision"]), max_length=int(p["max_length"]),
                       lr=float(p["lr"]), epochs=int(p["epochs"]), batch_size=int(p["batch_size"]),
                       weight_decay=float(p["weight_decay"]), warmup_ratio=float(p["warmup_ratio"]),
                       patience=int(p["patience"]), seed=int(p["seed"]), device="cpu")


def git_commit() -> str:
    import subprocess

    r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else "no-git"


def main() -> int:
    quiet()
    import bimai.hf.data as hfdata
    from bimai.hf.train import evaluate_split, save_classifier, train_trainer

    params = load_params()
    p = params["train"]
    cfg = make_config(p)
    # данные конвейера, а не runs/ch17/prepared: подменяем путь по умолчанию у загрузчика гл. 19
    hfdata.load_intents = functools.partial(hfdata.load_intents, prepared=PREPARED)

    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg)
        lines.append(msg)

    t0 = time.perf_counter()
    model, tok, dsd, best = train_trainer(cfg, MODEL_DIR, log=log)
    history = [{"epoch": int(m[1]), "train_loss": float(m[2]), "val_loss": float(m[3]), "val_macro_f1": float(m[4]),
                "val_accuracy": float(m[5])} for m in (EPOCH_RE.search(s) for s in lines) if m]
    if MODEL_DIR.exists():
        shutil.rmtree(MODEL_DIR)                       # выход DVC пересоздаётся целиком
    test = evaluate_split(model, tok, dsd["test"], cfg.max_length)     # карточке модели (гл. 19) нужны метрики test
    save_classifier(model.cpu(), tok, MODEL_DIR, cfg,
                    {**best, **{f"test_{k}": v for k, v in test.items() if not k.startswith("_")}},
                    dsd=dsd, extra={"loop": "trainer", "pipeline": "dvc"})
    shutil.rmtree(MODEL_DIR.parent / f"{MODEL_DIR.name}-checkpoints", ignore_errors=True)   # 600+ МБ состояния
    report = {"best_val_macro_f1": round(best["best_val_macro_f1"], 4), "epochs_run": int(best["epochs_run"]),
              "best_checkpoint": best["best_checkpoint"], "history": history}
    write_json(REPORTS / "train.json", report)
    print(f"train: лучшая val macro-F1 {report['best_val_macro_f1']}, эпох {report['epochs_run']}, "
          f"{time.perf_counter() - t0:.0f} с → {MODEL_DIR}")

    if os.environ.get("MLFLOW_TRACKING_URI"):
        log_to_mlflow(params, report, best)
    else:
        RUN_ID_FILE.unlink(missing_ok=True)
    return 0


def log_to_mlflow(params: dict, report: dict, best: dict) -> None:
    import json

    import mlflow

    manifest = json.loads((PREPARED / "manifest.json").read_text(encoding="utf-8"))
    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", "normabim-intents"))
    exp_name = os.environ.get("DVC_EXP_NAME", "")          # DVC задаёт имя эксперимента при `dvc exp run`
    with mlflow.start_run(run_name=exp_name or None) as run:
        mlflow.log_params({f"train.{k}": v for k, v in params["train"].items()})
        mlflow.log_params({"data.source_sha256": manifest["source_sha256"], "data.rows": manifest["rows"]})
        mlflow.set_tags({"git_commit": git_commit(), "dvc_exp": exp_name, "stage": "train",
                         "base_model": params["train"]["model"], "data_sha256": manifest["source_sha256"][:16]})
        for h in report["history"]:
            mlflow.log_metrics({k: v for k, v in h.items() if k != "epoch"}, step=h["epoch"])
        mlflow.log_metrics({"best_val_macro_f1": report["best_val_macro_f1"], "train_seconds": best["train_seconds"]})
        RUN_ID_FILE.write_text(run.info.run_id)
        print(f"mlflow: run {run.info.run_id} в эксперименте {run.info.experiment_id}")


if __name__ == "__main__":
    raise SystemExit(main())
