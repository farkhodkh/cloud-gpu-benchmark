# ch22/lab22_3_tests.py
"""Лаба 22.3. Тесты и барьер качества: pytest (юнит + сервис + конфиги), поведенческие тесты, барьер модели
против чемпиона на трёх кандидатах, системный барьер гл. 15.

Нужны лабы 22.1–22.2 (runs/ch22/repo с экспериментами mlf-*).
  python ch22/lab22_3_tests.py      # ~2 мин
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BL, REPO, sh


def step(t: str) -> None:
    print(f"\n== {t} ==")


def main() -> None:
    step("1. pytest: тесты гл. 22 (без Docker и GPU; живой Triton — только с TRITON_URL)")
    sh("python -m pytest -q tests/test_mlops.py -p no:cacheprovider -rs", cwd=BL, tail=6)
    step("2. pytest: весь набор курса (регрессия других глав)")
    sh("python -m pytest -q tests -p no:cacheprovider", cwd=BL, tail=2)

    step("3. Поведенческие тесты текущего чемпиона (CheckList: MFT / INV / DIR)")
    sh("python -c 'from bimai.hf.infer import IntentClassifierORT as C;from mlops.behavior import run_behavior,format_behavior;"
       "print(format_behavior(run_behavior(C(\"runs/ch22/dvc/onnx/model.onnx\"))))'", tail=25)

    champ = json.loads((REPO / "reports/eval.json").read_text())["test"]["macro_f1"]
    print(f"\nчемпион (HEAD, reports/eval.json): macro-F1 {champ}")
    step("4. Кандидат A — эксперимент mlf-lr5e-5: выше F1, но плохо откалиброван")
    sh("dvc exp apply mlf-lr5e-5 && git diff --stat -- params.yaml reports/", tail=8)
    r = sh(f"python -m mlops.gate --champion-f1 {champ}", check=False, tail=12)
    print(f"  → код выхода {r.returncode}: CI остановит PR")

    step("5. Кандидат B — эксперимент mlf-maxlen24")
    sh("git checkout -q -- . && dvc exp apply mlf-maxlen24 && git diff --stat -- params.yaml reports/", tail=8)
    r = sh(f"python -m mlops.gate --champion-f1 {champ} --json runs/ch22/gate_maxlen24.json", check=False, tail=12)
    print(f"  → код выхода {r.returncode}")

    step("6. Кандидат C — данные v2 из лабы 22.1 (коммит отменён в 22.2): отчёты из истории git")
    sh("git log --oneline --grep 'intents v2' | tail -1 && "
       "git show $(git log --format=%h --grep 'intents v2' | tail -1):reports/eval.json > runs/ch22/eval_v2.json && "
       "git show $(git log --format=%h --grep 'intents v2' | tail -1):reports/export.json > runs/ch22/export_v2.json",
       tail=3)
    r = sh(f"python -m mlops.gate --eval runs/ch22/eval_v2.json --export runs/ch22/export_v2.json --champion-f1 {champ}",
           check=False, tail=12)
    print(f"  → код выхода {r.returncode}")

    step("7. Рабочая копия — обратно к чемпиону; системный барьер гл. 15 (RAG, агенты, безопасность, LLM-судья)")
    sh("git checkout -q -- . && dvc checkout -q; git status --short | wc -l", tail=2)
    sh("python -m mlops.gate --with-ch15", grep=("Барьер", "ИТОГ", "ПРОВАЛ", "FAIL"), check=False)


if __name__ == "__main__":
    main()
