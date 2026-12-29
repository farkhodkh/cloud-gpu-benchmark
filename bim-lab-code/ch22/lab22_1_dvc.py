# ch22/lab22_1_dvc.py
"""Лаба 22.1. Репозиторий ML-проекта, DVC: версия данных, конвейер prepare → train → evaluate → export,
эксперименты с параметрами, удалённое хранилище, «машина времени» по данным.

Работаем в учебной копии runs/ch22/repo (git init внутри), чтобы не превращать сам bim-lab-code в git-репозиторий:
в вашем проекте те же команды выполняются в корне репозитория.

  python ch22/lab22_1_dvc.py              # всё по шагам (~5 мин на M4 Pro, CPU)
"""
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REMOTE, REPO, RUNS, build_repo, sh

DATA = "bimai/data/intents/intents.jsonl"
FEEDBACK = [  # новые размеченные запросы из обратной связи пользователей (в train; формулировки «из жизни»)
    ("norms_question", "а по нормам какой уклон пандуса для маломобильных максимум"),
    ("norms_question", "какой класс конструктивной пожарной опасности нужен для школы"),
    ("design_request", "хотим поликлинику на 300 посещений в смену, сделайте проект"),
    ("design_request", "нужно запроектировать склад-ангар 36х72 под стеллажи"),
    ("load_calculation", "хватит ли плиты 200 мм под нагрузку от оборудования 5 кПа, пролёт 6 м"),
    ("load_calculation", "посчитайте осадку столбчатого фундамента на глине, нагрузка 900 кН"),
    ("estimate_request", "во сколько обойдётся устройство кровли 1500 квадратов из профнастила"),
    ("estimate_request", "прикиньте цену фасадных работ на десятиэтажке"),
    ("documentation_request", "из каких томов состоит проект для экспертизы"),
    ("documentation_request", "что кладут в раздел про пожарную безопасность"),
    ("out_of_scope", "где купить недорогой робот-пылесос"),
    ("out_of_scope", "посоветуйте сериал на выходные"),
]


def step(title: str) -> None:
    print(f"\n== {title} ==")


def main() -> None:
    t_all = time.time()
    RUNS.mkdir(parents=True, exist_ok=True)
    for d in (REMOTE, RUNS / "clone"):
        shutil.rmtree(d, ignore_errors=True)

    step("1. Репозиторий: структура и первый коммит (данные пока в git)")
    build_repo()
    sh("git add -A && git commit -qm 'NormaBIM intent classifier: code, pipeline, CI' && git log --oneline | head -1")
    sh("ls -1A && echo && find mlops -maxdepth 2 -name '*.py' | sort | head -20", tail=None)

    step("2. dvc init; датасет переходит из git в DVC")
    sh("dvc init -q && git rm -q --cached " + DATA)
    sh(f"dvc add {DATA}")
    sh(f"cat {DATA}.dvc && cat bimai/data/intents/.gitignore", tail=None)
    sh(f"md5 -q {DATA} 2>/dev/null || md5sum {DATA}")
    sh("dvc remote add -d localstore ../../dvc-remote && cat .dvc/config", tail=None)
    sh("git add -A && git commit -qm 'data: intents v1 under DVC; local remote' && git log --oneline | head -1")

    step("3. dvc repro: весь конвейер с нуля")
    sh("dvc dag", tail=None)
    sh("dvc repro", grep=("Running stage", "prepare:", "train:", "evaluate:", "export:", "Generating lock",
                         "Updating lock", "To track"))
    lock = (REPO / "dvc.lock").read_text()
    print("  dvc.lock (фрагмент шага train):")
    seg = lock[lock.index("  train:"):lock.index("  evaluate:")]
    print("\n".join("    " + x for x in seg.splitlines()[:22]))
    r = sh("dvc metrics show --json", show=False)
    m = json.loads(r.stdout)[""]["data"]                       # {файл: {"data": {...}}} для рабочей копии
    print("$ dvc metrics show   (сводка: test и поведенческие тесты из reports/eval.json)")
    print("  ", m["reports/eval.json"]["data"]["test"])
    print("  ", {k: v for k, v in m["reports/eval.json"]["data"]["behavior"].items() if k in ("pass_rate", "n", "MFT", "DIR")})
    sh("git add -A && git commit -qm 'pipeline: baseline model' && git log --oneline | head -1")

    step("4. Повторный dvc repro: ничего не изменилось → ничего не считается")
    sh("dvc repro")

    step("5. Эксперименты: dvc exp run --temp -S (без коммита, рабочая копия не меняется), сравнение")
    sh("dvc exp run --temp -n lr5e-5 -S train.lr=0.00005", grep=("Running stage", "train:", "evaluate:", "Ran experiment", "Reproduced"))
    sh("dvc exp run --temp -n maxlen24 -S train.max_length=24", grep=("Running stage", "train:", "evaluate:", "Ran experiment", "Reproduced"))
    sh("dvc exp show --md --no-pager --drop '.*' --keep "
       "'Experiment|train.lr|train.max_length|test.macro_f1|test.hand_accuracy|long_gt12.accuracy|behavior.pass_rate'",
       tail=None)
    sh("dvc exp diff main maxlen24 --md 2>/dev/null | head -14 || true", tail=None)

    step("6. Плохие данные останавливают конвейер (почти-дубль тестовой строки в train)")
    rows = [json.loads(x) for x in (REPO / DATA).read_text(encoding="utf-8").splitlines()]
    t = next(r for r in rows if r["split"] == "test" and r["source"] == "hand")
    bad = {"id": "fb-leak-1", "text": t["text"] + "!", "intent": t["intent"], "split": "train", "source": "hand"}
    original = (REPO / DATA).read_text(encoding="utf-8")
    (REPO / DATA).write_text(original + json.dumps(bad, ensure_ascii=False) + "\n", encoding="utf-8")
    sh("dvc status", tail=None)
    sh("dvc repro", check=False, grep=("Running stage", "почти-дубл", "точных дублей", "ERROR", "failed"))
    (REPO / DATA).write_text(original, encoding="utf-8")
    print("  → строку убрали: в git и DVC ничего не попало")

    step("7. Данные v2: +12 размеченных запросов из обратной связи")
    extra = [{"id": f"fb-{i:04d}", "text": tx, "intent": it, "split": "train", "source": "hand"}
             for i, (it, tx) in enumerate(FEEDBACK, 1)]
    (REPO / DATA).write_text(original + "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in extra), encoding="utf-8")
    sh(f"dvc add {DATA} && git diff --stat")
    sh("dvc repro", grep=("Running stage", "prepare:", "train:", "evaluate:", "export:"))
    sh("dvc metrics diff --md", tail=None)
    sh("git add -A && git commit -qm 'data: intents v2 (+12 feedback rows), retrained' && git log --oneline", tail=None)

    step("8. dvc push: данные и модели — в удалённое хранилище")
    sh("dvc push")
    sh("du -sh ../../dvc-remote && find ../../dvc-remote -type f | wc -l")

    step("9. Машина времени: данные v1 ↔ v2 по коммиту")
    sh(f"git checkout -q HEAD~1 -- {DATA}.dvc && dvc checkout {DATA} && wc -l {DATA}")
    sh(f"git checkout -q HEAD -- {DATA}.dvc && dvc checkout {DATA} && wc -l {DATA}")

    step("10. Чистый клон: git clone + dvc pull восстанавливают артефакты байт в байт")
    sh("git clone -q repo clone", cwd=RUNS)
    sh("dvc pull", cwd=RUNS / "clone")
    sh("shasum -a 256 runs/ch22/dvc/onnx/model.onnx ../repo/runs/ch22/dvc/onnx/model.onnx", cwd=RUNS / "clone", tail=None)
    sh("dvc status", cwd=RUNS / "clone")
    print(f"\nвсего {time.time() - t_all:.0f} с")


if __name__ == "__main__":
    main()
