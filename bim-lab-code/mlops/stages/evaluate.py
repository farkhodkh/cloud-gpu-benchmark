"""Шаг evaluate: метрики test, срезы, калибровка, поведенческие тесты → reports/eval.json и графики DVC.

    python -m mlops.stages.evaluate
    dvc metrics show          # сводка метрик (reports/*.json)
    dvc plots show            # confusion.csv и reliability.csv → HTML

Срезы (slices) — метрика на подгруппах: источник (hand — живые фразы, corpus — эталоны курса) и длина запроса.
Среднее по test может расти, пока важный срез падает; барьер (mlops/gate.py) смотрит и на срезы.
"""
from __future__ import annotations

import csv
import os

import numpy as np

from bimai.hf import quiet
from mlops import load_params, write_json
from mlops.stages import MODEL_DIR, PREPARED, REPORTS


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> tuple[float, list[dict]]:
    """Expected Calibration Error: Σ |B|/N · |acc(B) − conf(B)| по корзинам уверенности."""
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total, rows = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if not m.any():
            continue
        acc, c = float((pred[m] == y[m]).mean()), float(conf[m].mean())
        total += m.mean() * abs(acc - c)
        rows.append({"bin": f"{hi:.1f}", "confidence": round(c, 4), "accuracy": round(acc, 4), "n": int(m.sum())})
    return round(float(total), 4), rows


def length_bucket(text: str) -> str:
    n = len(text.split())
    return "short_le5" if n <= 5 else "medium_6_12" if n <= 12 else "long_gt12"


def main() -> int:
    quiet()
    from sklearn.metrics import classification_report

    from bimai.ds.schema import INTENTS
    from bimai.hf.data import load_intents
    from bimai.hf.infer import IntentClassifierHF, softmax
    from bimai.hf.train import evaluate_split
    from mlops.behavior import format_behavior, run_behavior

    p = load_params()
    clf = IntentClassifierHF(MODEL_DIR, max_length=p["train"]["max_length"])
    dsd = load_intents(PREPARED)
    test = dsd["test"]
    m = evaluate_split(clf.model, clf.tok, test, p["train"]["max_length"])
    logits = m.pop("_logits")
    probs = softmax(logits)
    y = np.array(list(test["label"]))
    pred = probs.argmax(1)
    texts = list(test["text"])

    rep = classification_report(y, pred, labels=list(range(len(INTENTS))), target_names=list(INTENTS),
                                output_dict=True, zero_division=0)
    e, rel = ece(probs, y, p["evaluate"]["ece_bins"])
    buckets = np.array([length_bucket(t) for t in texts])
    slices = {b: {"n": int((buckets == b).sum()), "accuracy": round(float((pred[buckets == b] == y[buckets == b]).mean()), 4)}
              for b in ("short_le5", "medium_6_12", "long_gt12") if (buckets == b).any()}
    beh = run_behavior(clf)

    out = {
        "test": {"macro_f1": round(m["macro_f1"], 4), "accuracy": round(m["accuracy"], 4),
                 "hand_accuracy": round(m.get("hand_accuracy", float("nan")), 4),
                 "corpus_accuracy": round(m.get("corpus_accuracy", float("nan")), 4), "n": len(y),
                 "ece": e, "min_class_f1": round(min(rep[c]["f1-score"] for c in INTENTS), 4)},
        "per_class_f1": {c: round(rep[c]["f1-score"], 4) for c in INTENTS},
        "slices_length": slices,
        "behavior": {"pass_rate": beh["pass_rate"], "n": beh["n"],
                     **{k: v["pass_rate"] for k, v in beh["suites"].items()}},
    }
    write_json(REPORTS / "eval.json", out)
    plots = REPORTS / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    with open(plots / "confusion.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["actual", "predicted"])
        w.writerows([INTENTS[a], INTENTS[b]] for a, b in zip(y, pred))
    with open(plots / "reliability.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["bin", "confidence", "accuracy", "n"], lineterminator="\n")
        w.writeheader()
        w.writerows(rel)
    print(f"evaluate: test macro-F1 {out['test']['macro_f1']}, hand {out['test']['hand_accuracy']}, "
          f"ECE {e}, поведенческие {beh['pass_rate']:.1%}")
    print(format_behavior(beh))
    if os.environ.get("MLFLOW_TRACKING_URI"):
        log_to_mlflow(out)
    return 0


def log_to_mlflow(out: dict) -> None:
    import mlflow

    from mlops.stages.train import RUN_ID_FILE

    if not RUN_ID_FILE.exists():
        return
    with mlflow.start_run(run_id=RUN_ID_FILE.read_text().strip()):
        mlflow.log_metrics({f"test_{k}": v for k, v in out["test"].items() if k != "n"})
        mlflow.log_metrics({f"f1_{k}": v for k, v in out["per_class_f1"].items()})
        mlflow.log_metric("behavior_pass_rate", out["behavior"]["pass_rate"])
        mlflow.log_artifact(str(REPORTS / "eval.json"))
        mlflow.log_artifact(str(REPORTS / "plots" / "confusion.csv"), artifact_path="plots")


if __name__ == "__main__":
    raise SystemExit(main())
