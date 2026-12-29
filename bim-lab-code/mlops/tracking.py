"""MLflow: модель в запуске, реестр моделей, алиасы champion / challenger, загрузка по алиасу.

    export MLFLOW_TRACKING_URI=http://127.0.0.1:5055
    python -m mlops.tracking show                                  # версии, алиасы, теги
    python -m mlops.tracking register --run-id <id> --alias challenger
    python -m mlops.tracking alias --version 2 --alias champion    # выкатка = перевесить алиас
    python -m mlops.tracking predict --alias champion "Что входит в раздел АР?"

Стадии Staging/Production (transition_model_version_stage) в MLflow устарели с 2.9: вместо них — алиасы
(изменяемые имена-указатели на версию) и теги (произвольные метки: прошёл барьер, хеш данных, коммит).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mlops import MODEL_NAME

PYFUNC_FILE = Path(__file__).with_name("pyfunc_intent.py")
MODEL_URI_FILE = Path("runs/ch22/dvc/mlflow_model_uri.txt")
INPUT_EXAMPLE = ["Что входит в раздел АР?", "Спроектируй пятиэтажный жилой дом в Казани"]


def pip_requirements() -> list[str]:
    import numpy
    import onnxruntime
    import pandas
    import tokenizers

    return [f"onnxruntime=={onnxruntime.__version__}", f"tokenizers=={tokenizers.__version__}",
            f"numpy=={numpy.__version__}", f"pandas=={pandas.__version__}"]


def log_bundle(bundle_dir: str | Path, name: str = "intent_onnx", metadata: dict | None = None):
    """Залогировать ONNX-пакет как pyfunc-модель в АКТИВНЫЙ запуск. Возвращает ModelInfo (model_uri = models:/m-…)."""
    import mlflow
    import pandas as pd

    return mlflow.pyfunc.log_model(
        name=name, python_model=str(PYFUNC_FILE), artifacts={"bundle": str(bundle_dir)},
        input_example=pd.DataFrame({"text": INPUT_EXAMPLE}), pip_requirements=pip_requirements(),
        metadata=metadata or {})


def log_bundle_to_run(bundle_dir: str | Path, export_metrics: dict) -> str | None:
    """Вызов из шага export: дописать модель и метрики паритета в запуск, открытый шагом train."""
    import mlflow

    from mlops.stages.train import RUN_ID_FILE

    if not RUN_ID_FILE.exists():
        return None
    with mlflow.start_run(run_id=RUN_ID_FILE.read_text().strip()):
        mlflow.log_metrics({"parity_max_abs_logit": export_metrics["parity_max_abs_logit"],
                            "onnx_mb": export_metrics["onnx_mb"]})
        info = log_bundle(bundle_dir, metadata={"onnx_sha256": export_metrics["onnx_sha256"]})
        mlflow.set_tag("model_uri", info.model_uri)
    MODEL_URI_FILE.write_text(info.model_uri)
    print(f"mlflow: модель {info.model_uri}")
    return info.model_uri


def register(run_id: str, name: str = MODEL_NAME, alias: str | None = None, tags: dict | None = None,
             description: str = ""):
    """Версия в реестре из модели запуска. Номер версии растёт сам: 1, 2, 3… Алиас — по желанию."""
    import mlflow
    from mlflow import MlflowClient

    c = MlflowClient()
    run = c.get_run(run_id)
    uri = run.data.tags.get("model_uri")
    if not uri:
        raise SystemExit(f"в запуске {run_id} нет тега model_uri — шаг export не логировал модель")
    mv = mlflow.register_model(uri, name, tags={"data_sha256": run.data.tags.get("data_sha256", ""),
                                                "git_commit": run.data.tags.get("git_commit", ""),
                                                "test_macro_f1": str(run.data.metrics.get("test_macro_f1", "")),
                                                **(tags or {})})
    if description:
        c.update_model_version(name, mv.version, description=description)
    if alias:
        c.set_registered_model_alias(name, alias, mv.version)
    return mv


def publish(bundle_dir: str | Path, alias: str | None = None, tags: dict | None = None,
            reports: Path = Path("reports"), params_path: str = "params.yaml", name: str = MODEL_NAME):
    """Один вызов для CI-выпуска: запуск MLflow (параметры, метрики из reports/, теги) + модель + версия в реестре."""
    import mlflow

    from mlops import load_params

    params = load_params(params_path)
    ev = json.loads((reports / "eval.json").read_text(encoding="utf-8"))
    ex = json.loads((reports / "export.json").read_text(encoding="utf-8"))
    mlflow.set_experiment("normabim-intents")
    with mlflow.start_run(run_name=f"publish-{(tags or {}).get('release', 'manual')}") as run:
        mlflow.log_params({f"train.{k}": v for k, v in params["train"].items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in ev["test"].items() if k != "n"})
        mlflow.log_metric("behavior_pass_rate", ev["behavior"]["pass_rate"])
        mlflow.set_tags({"stage": "publish", **(tags or {})})
        info = log_bundle(bundle_dir, metadata={"onnx_sha256": ex.get("onnx_sha256", "")})
        mlflow.set_tag("model_uri", info.model_uri)
    return register(run.info.run_id, name=name, alias=alias, tags=tags)


def set_alias(version: int | str, alias: str, name: str = MODEL_NAME) -> None:
    from mlflow import MlflowClient

    MlflowClient().set_registered_model_alias(name, alias, str(version))


def version_by_alias(alias: str, name: str = MODEL_NAME):
    from mlflow import MlflowClient

    return MlflowClient().get_model_version_by_alias(name, alias)


def download_bundle(version: int | str, dst: str | Path, name: str = MODEL_NAME) -> Path:
    """Скачать ONNX-пакет версии из хранилища артефактов (для деплоя в Triton). Возвращает каталог пакета."""
    import mlflow

    local = Path(mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{name}/{version}", dst_path=str(dst)))
    hits = list(local.rglob("model.onnx"))
    if not hits:
        raise FileNotFoundError(f"model.onnx не найден в {local}")
    return hits[0].parent


def show(name: str = MODEL_NAME) -> str:
    from mlflow import MlflowClient

    c = MlflowClient()
    rm = c.get_registered_model(name)
    aliases = {v: k for k, v in rm.aliases.items()} if isinstance(rm.aliases, dict) else {}
    lines = [f"модель {name}: алиасы {rm.aliases}"]
    for mv in sorted(c.search_model_versions(f"name='{name}'"), key=lambda m: int(m.version)):
        tags = {k: v for k, v in mv.tags.items() if k in ("test_macro_f1", "gate", "data_sha256", "role")}
        lines.append(f"  v{mv.version:<3} run {mv.run_id[:8]}  alias={aliases.get(mv.version, '-'):<10} {tags}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NormaBIM: реестр моделей MLflow")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("show")
    r = sub.add_parser("register")
    r.add_argument("--run-id", required=True)
    r.add_argument("--alias")
    pb = sub.add_parser("publish")
    pb.add_argument("--bundle", type=Path, required=True)
    pb.add_argument("--alias")
    pb.add_argument("--tag", action="append", default=[], help="k=v, можно несколько")
    pb.add_argument("--quiet", action="store_true", help="напечатать только номер версии (для $GITHUB_OUTPUT)")
    a = sub.add_parser("alias")
    a.add_argument("--version", required=True)
    a.add_argument("--alias", required=True)
    pr = sub.add_parser("predict")
    pr.add_argument("--alias", default="champion")
    pr.add_argument("texts", nargs="+")
    args = ap.parse_args(argv)
    if args.cmd == "show":
        print(show())
    elif args.cmd == "register":
        mv = register(args.run_id, alias=args.alias)
        print(f"зарегистрирована версия {mv.version}")
    elif args.cmd == "publish":
        mv = publish(args.bundle, alias=args.alias, tags=dict(t.split("=", 1) for t in args.tag))
        print(mv.version if args.quiet else f"опубликована версия {mv.version} (alias {args.alias})")
    elif args.cmd == "alias":
        set_alias(args.version, args.alias)
        print(f"{args.alias} → v{args.version}")
    else:
        import mlflow
        import pandas as pd
        m = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{args.alias}")
        print(json.dumps(m.predict(pd.DataFrame({"text": args.texts})).to_dict("records"), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
