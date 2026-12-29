#!/usr/bin/env sh
# ch15/ci_gate.sh — шаг CI перед слиянием (GitHub Actions, GitLab CI, Jenkins — одинаково: одна команда).
# Код возврата 1 блокирует merge request. Без GPU и без внешних API: < 1 минуты на CPU.
set -eu
cd "$(dirname "$0")/.."
python -m pytest -q tests                       # модульные тесты: функции и контракты
python ch15/lab15_2_regression_gate.py --ci     # оценки против bimai/evals/baseline.json
# Базовую линию обновляют ОСОЗНАННО, отдельным коммитом с объяснением, почему метрика изменилась:
#   python ch15/lab15_1_eval_suite.py --save-baseline && git add bimai/evals/baseline.json
