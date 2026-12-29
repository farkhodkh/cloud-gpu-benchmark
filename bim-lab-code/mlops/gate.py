"""Барьер качества модели для CI/CD: пороги классификатора + сравнение с чемпионом + барьер системы гл. 15.

    python -m mlops.gate                                   # reports/eval.json + reports/export.json против params.gate
    python -m mlops.gate --champion-f1 0.9174              # + не хуже чемпиона (значение из реестра MLflow)
    python -m mlops.gate --with-ch15                       # + регрессионный барьер RAG/расчётов гл. 15 (bimai.evals)
    python -m mlops.gate --json runs/ch22/gate.json        # отчёт для артефакта CI

Код возврата 0 — можно регистрировать/выкатывать, 1 — нельзя. Правила — те же три вида, что в гл. 15
(min / higher / lower), чтобы команда читала один язык барьеров; функции compare/format_gate — из bimai.evals.gate.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bimai.evals.gate import GateResult, compare, format_gate
from mlops import load_params, write_json


def flatten_model_reports(eval_rep: dict, export_rep: dict) -> dict[str, float]:
    t = eval_rep["test"]
    return {"clf.macro_f1": t["macro_f1"], "clf.hand_accuracy": t["hand_accuracy"], "clf.min_class_f1": t["min_class_f1"],
            "clf.ece": t["ece"], "clf.behavior_pass": eval_rep["behavior"]["pass_rate"],
            "clf.onnx_parity_ok": 1.0 if export_rep.get("parity_ok") else 0.0}


def model_gates(g: dict) -> dict[str, tuple[str, float]]:
    return {"clf.macro_f1": ("min", g["min_macro_f1"]), "clf.hand_accuracy": ("min", g["min_hand_accuracy"]),
            "clf.min_class_f1": ("min", g["min_class_f1"]), "clf.behavior_pass": ("min", g["min_behavior_pass"]),
            "clf.onnx_parity_ok": ("min", 1.0)}


def check_model(eval_rep: dict, export_rep: dict, g: dict, champion_f1: float | None = None) -> list[GateResult]:
    cur = flatten_model_reports(eval_rep, export_rep)
    res = compare(cur, {}, model_gates(g))
    ece = cur["clf.ece"]
    res.append(GateResult("clf.ece", f"≤ {g['max_ece']}", None, ece, ece <= g["max_ece"] + 1e-9))
    if champion_f1 is not None:                       # «higher»: претендент против чемпиона из реестра
        res += compare({"clf.macro_f1_vs_champion": cur["clf.macro_f1"]}, {"clf.macro_f1_vs_champion": champion_f1},
                       {"clf.macro_f1_vs_champion": ("higher", g["max_drop_vs_champion"])})
    return res


def check_system() -> list[GateResult]:
    """Барьер гл. 15 (как ch15/lab15_2_regression_gate.py --ci): ретривер, RAG, расчёты, спецификация, guard."""
    from bimai.evals.gate import load_baseline
    from bimai.evals.suite import SuiteConfig, flatten, run_suite

    rep = run_suite(SuiteConfig(retriever="hybrid", llm="fake", sections=("calc", "retrieval", "rag", "spec", "e2e", "guard")),
                    log=lambda *_: None)
    return compare(flatten(rep), load_baseline())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NormaBIM: барьер качества модели")
    ap.add_argument("--eval", type=Path, default=Path("reports/eval.json"))
    ap.add_argument("--export", type=Path, default=Path("reports/export.json"))
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--champion-f1", type=float)
    ap.add_argument("--with-ch15", action="store_true")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    g = load_params(a.params)["gate"]
    ev = json.loads(a.eval.read_text(encoding="utf-8"))
    ex = json.loads(a.export.read_text(encoding="utf-8")) if a.export.exists() else {}
    res = check_model(ev, ex, g, a.champion_f1)
    print("== модель (классификатор намерений)")
    print(format_gate(res))
    if a.with_ch15:
        sys_res = check_system()
        print("\n== система (барьер гл. 15)")
        print(format_gate(sys_res))
        res += sys_res
    ok = all(r.ok for r in res)
    if a.json:
        write_json(a.json, {"passed": ok, "results": [r.__dict__ for r in res]})
    print(f"\nИТОГ: {'ПРОЙДЕН' if ok else 'НЕ ПРОЙДЕН'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
