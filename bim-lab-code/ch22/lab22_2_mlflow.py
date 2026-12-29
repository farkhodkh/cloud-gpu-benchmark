# ch22/lab22_2_mlflow.py
"""Лаба 22.2. MLflow: сервер трекинга (sqlite + каталог артефактов), запуски из DVC-экспериментов, сравнение,
реестр моделей, алиасы champion/challenger, загрузка по алиасу, MLflow Projects.

Нужен результат лабы 22.1 (runs/ch22/repo).

  python ch22/lab22_2_mlflow.py            # ~4–5 мин; сервер останавливается в конце
  python ch22/lab22_2_mlflow.py --keep     # оставить сервер: http://127.0.0.1:5055
"""
import json
import os
import shutil
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BL, MLFLOW_DIR, MLFLOW_URI, REPO, sh, start_mlflow, stop_mlflow


def step(t: str) -> None:
    print(f"\n== {t} ==")


def main() -> None:
    if not (REPO / ".dvc").exists():
        sys.exit("сначала лаба 22.1: python ch22/lab22_1_dvc.py")
    os.environ["MLFLOW_TRACKING_URI"] = MLFLOW_URI
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"
    warnings.filterwarnings("ignore", message=".*type hints.*")   # pyfunc без type hints: подпись — из input_example
    sys.path.insert(0, str(REPO))                       # mlops.* из учебного репозитория

    step("0. Данные v2 ухудшили модель (разбор — в лабе 22.3): откатываем коммит, данные — следом")
    head = sh("git log -1 --format=%s", show=False).stdout.strip()
    if head.startswith("data: intents v2"):          # повторный запуск лабы не отменяет отмену
        sh("git revert --no-edit HEAD | head -2 && dvc checkout && wc -l bimai/data/intents/intents.jsonl")
    else:
        print(f"  HEAD: {head!r} — откат уже выполнен")
    for f in ("MLproject", "python_env.yaml"):          # MLflow Projects — в репозиторий
        shutil.copy2(BL / f, REPO / f)
    shutil.copytree(BL / "mlops", REPO / "mlops", dirs_exist_ok=True,   # свежая обвязка MLOps из bim-lab-code
                    ignore=shutil.ignore_patterns("__pycache__"))
    sh("git add -A && (git diff --cached --quiet || git commit -qm 'mlflow project file') && git log --oneline | head -3", tail=None)

    step("1. Сервер трекинга")
    shutil.rmtree(MLFLOW_DIR, ignore_errors=True)       # лаба с чистого листа: реестр пуст
    srv = start_mlflow()
    try:
        run(srv)
    finally:
        if "--keep" not in sys.argv:
            stop_mlflow(srv)


def run(srv) -> None:
    import mlflow
    import pandas as pd
    from mlflow import MlflowClient

    from mlops import MODEL_NAME
    from mlops.tracking import register, set_alias, show

    step("2. Три эксперимента DVC → три запуска MLflow (MLFLOW_TRACKING_URI в окружении шагов)")
    menv = {"MLFLOW_TRACKING_URI": MLFLOW_URI, "MLFLOW_EXPERIMENT_NAME": "normabim-intents"}
    g = ("Running stage 'train'", "train:", "evaluate:", "mlflow:", "Ran experiment")
    sh("dvc exp run --temp -f -n mlf-baseline", grep=g, extra_env=menv)
    sh("dvc exp run --temp -f -n mlf-lr5e-5 -S train.lr=0.00005", grep=g, extra_env=menv)
    sh("dvc exp run --temp -f -n mlf-maxlen24 -S train.max_length=24", grep=g, extra_env=menv)

    step("3. Сравнение запусков: mlflow.search_runs")
    df = mlflow.search_runs(experiment_names=["normabim-intents"], order_by=["attributes.start_time ASC"])
    cols = {"tags.mlflow.runName": "run", "params.train.lr": "lr", "params.train.max_length": "max_len",
            "metrics.test_macro_f1": "macro_f1", "metrics.test_hand_accuracy": "hand_acc", "metrics.test_ece": "ece",
            "metrics.behavior_pass_rate": "behavior", "metrics.best_val_macro_f1": "val_f1",
            "tags.data_sha256": "data_sha"}
    table = df[list(cols)].rename(columns=cols)
    print(table.to_string(index=False))
    runs = {r["run"]: rid for r, rid in zip(table.to_dict("records"), df["run_id"])}
    c = MlflowClient()
    hist = c.get_metric_history(runs["mlf-baseline"], "val_macro_f1")
    print("история val_macro_f1 (baseline) по эпохам:", [(h.step, round(h.value, 4)) for h in hist])
    arts = [a.path for a in c.list_artifacts(runs["mlf-baseline"])]
    print("артефакты запуска:", arts)

    step("4. Реестр: baseline → v1 @champion; maxlen24 → v2 @challenger; lr5e-5 не регистрируем (ECE > 0.10)")
    v1 = register(runs["mlf-baseline"], alias="champion", tags={"gate": "passed", "role": "baseline"},
                  description="rubert-tiny2, max_length 64, данные v1 (гл. 19 рецепт)")
    v2 = register(runs["mlf-maxlen24"], alias="challenger", tags={"gate": "passed", "role": "candidate"},
                  description="max_length 24: быстрее токенизация, macro-F1 выше на test")
    print(f"зарегистрированы v{v1.version}, v{v2.version}")
    print(show())

    step("5. Загрузка по алиасу и проверка предсказаний")
    texts = ["Что входит в раздел АР?", "Спроектируй пятиэтажный жилой дом 60 на 15 метров в Казани",
             "Сколько будет стоить кладка 300 м³ кирпича?", "Посоветуй рецепт борща"]
    champ = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion")
    print(champ.predict(pd.DataFrame({"text": texts})).to_string(index=False))
    print("метаданные модели:", champ.metadata.metadata, "| flavor:", list(champ.metadata.flavors))

    # паритет: pyfunc (tokenizers + ORT) против IntentClassifierORT (токенизатор transformers) на всём test
    from bimai.hf.infer import IntentClassifierORT
    rows = [json.loads(x) for x in (REPO / "bimai/data/intents/intents.jsonl").read_text(encoding="utf-8").splitlines()]
    test = [r for r in rows if r["split"] == "test"]
    bundle = Path(mlflow.artifacts.download_artifacts(f"models:/{MODEL_NAME}@champion", dst_path=str(MLFLOW_DIR / "dl")))
    onnx = next(bundle.rglob("model.onnx"))
    ref = IntentClassifierORT(onnx, max_length=64).predict([r["text"] for r in test])
    got = champ.predict(pd.DataFrame({"text": [r["text"] for r in test]}))
    agree = sum(a.intent == b for a, b in zip(ref, got["intent"])) / len(test)
    dconf = max(abs(a.confidence - b) for a, b in zip(ref, got["confidence"]))
    acc = sum(g == r["intent"] for g, r in zip(got["intent"], test)) / len(test)
    print(f"test {len(test)}: совпадение с IntentClassifierORT {agree:.1%}, max |Δconf| {dconf:.1e}, accuracy {acc:.4f}")

    step("6. Перевесить алиас = сменить модель для всех потребителей (без пересборки кода)")
    set_alias(v2.version, "champion")
    print("champion →", c.get_model_version_by_alias(MODEL_NAME, "champion").version,
          "| предсказание:", mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion").predict(
              pd.DataFrame({"text": texts[1:2]})).to_dict("records"))
    set_alias(v1.version, "champion")
    print("champion →", c.get_model_version_by_alias(MODEL_NAME, "champion").version, "(вернули; полноценный откат — лаба 22.6)")

    step("7. MLflow Projects: точка входа gate из MLproject")
    champ_f1 = c.get_run(runs["mlf-baseline"]).data.metrics["test_macro_f1"]
    sh(f"mlflow run . -e gate -P champion_f1={champ_f1} --env-manager local --experiment-name normabim-projects",
       grep=("clf.", "Барьер", "ИТОГ", "=== Run", "succeeded", "failed"), extra_env=menv)
    print(f"\nUI: {MLFLOW_URI}/#/models/{MODEL_NAME}")


if __name__ == "__main__":
    main()
