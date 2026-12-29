# ch22/lab22_4_actions.py
"""Лаба 22.4. GitHub Actions локально: проверка workflow (actionlint + shellcheck), граф задач, права, закрепление
версий действий, линтер кода (ruff), имитация шагов CI на учебном репозитории.

Настоящий запуск workflow требует репозитория на GitHub (в курсе ничего не создаётся и не пушится).
  python ch22/lab22_4_actions.py      # ~1–2 мин; нужен actionlint (brew install actionlint)
"""
import re
import shutil
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BL, sh

WF = BL / ".github" / "workflows"


def step(t: str) -> None:
    print(f"\n== {t} ==")


def main() -> None:
    if not shutil.which("actionlint"):
        sys.exit("нужен actionlint: brew install actionlint (или скрипт download-actionlint.bash, см. ci.yml)")

    step("1. actionlint: синтаксис, выражения ${{ }}, needs, типы входов, shellcheck для run:")
    sh("actionlint --version | head -1; shellcheck --version | sed -n 2p", cwd=BL, check=False)
    sh("actionlint -no-color .github/workflows/*.yml && echo 'actionlint: 0 замечаний'", cwd=BL)

    step("2. Ошибка нарочно: опечатка в needs и несуществующий контекст — actionlint ловит до пуша")
    bad = BL / "runs/ch22/bad.yml"
    bad.parent.mkdir(parents=True, exist_ok=True)
    text = (WF / "release.yml").read_text(encoding="utf-8")
    text = text.replace("needs: [build, register-model]\n", "needs: [biuld, register-model]\n", 1)
    text = text.replace("${{ github.sha }}", "${{ github.shaa }}", 1)
    bad.write_text(text, encoding="utf-8")
    sh(f"actionlint -no-color {bad.relative_to(BL)}", cwd=BL, check=False, tail=12)
    bad.unlink()

    step("3. Граф задач и защита (разбор YAML)")
    for name in ("ci.yml", "model.yml", "release.yml"):
        wf = yaml.safe_load((WF / name).read_text(encoding="utf-8"))
        on = wf.get(True) or wf.get("on")                 # YAML 1.1: ключ on читается как True
        print(f"{name}: триггеры {list(on)}; права по умолчанию {wf['permissions']}")
        for jid, job in wf["jobs"].items():
            needs = job.get("needs", [])
            needs = [needs] if isinstance(needs, str) else needs
            extra = []
            if job.get("environment"):
                extra.append(f"environment={job['environment'] if isinstance(job['environment'], str) else job['environment']['name']}")
            if job.get("permissions"):
                extra.append(f"permissions={job['permissions']}")
            if job.get("if"):
                extra.append(f"if: {job['if']}")
            print(f"   {jid:18} ← {', '.join(needs) or '—':32} {' '.join(extra)}")

    step("4. Действия закреплены версиями (никаких @main/@master)")
    uses = sorted({u for f in WF.glob("*.yml") for u in re.findall(r"uses:\s*([\w./-]+@[\w.-]+)", f.read_text())})
    for u in uses:
        print("  ", u)
    assert not [u for u in uses if u.endswith(("@main", "@master"))]
    print(f"всего действий: {len(uses)}")

    step("5. Задача lint локально: ruff (та же версия, что в ci.yml)")
    cmd = re.search(r"run: (uvx ruff@.+)", (WF / "ci.yml").read_text()).group(1)   # команда — прямо из ci.yml
    sh(cmd, cwd=BL, check=False, tail=15)
    sh("uvx ruff@0.17.8 check --isolated --select E4,E7,E9,F bimai tests --statistics | tail -4", cwd=BL, check=False,
       tail=6)
    print("  → код глав 01–21 пока вне строгой проверки: подключать постепенно, иначе CI красный с первого дня")

    step("6. Задача model локально: что CI положит в отчёт PR (dvc params/metrics diff против main)")
    sh("git checkout -q -b pr/maxlen24 && dvc exp apply -q mlf-maxlen24 && git add -A && git commit -qm 'exp: max_length 24'",
       tail=3)
    sh("dvc params diff main --md", tail=8)
    sh("dvc metrics diff main --md | grep -E 'Path|---|macro_f1|hand_acc|ece|pass_rate'", tail=12)
    sh("python -m mlops.gate --champion-f1 $(git show main:reports/eval.json | python -c "
       "'import json,sys;print(json.load(sys.stdin)[\"test\"][\"macro_f1\"])') | tail -2", tail=3)
    sh("git checkout -q main && dvc checkout -q && git branch -D pr/maxlen24 | head -1", tail=2)

    step("7. Чего нет в репозитории: секретов")
    sh("git grep -nIE '(ghp_|github_pat_|hf_[A-Za-z0-9]{30}|AKIA[0-9A-Z]{16}|BEGIN (RSA|OPENSSH) PRIVATE)' -- . "
       "|| echo 'секретов не найдено'", check=False, tail=5)


if __name__ == "__main__":
    main()
