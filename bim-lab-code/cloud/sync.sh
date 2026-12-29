#!/usr/bin/env bash
# cloud/sync.sh — перенос кода на облачный инстанс и забор результатов обратно (rsync поверх SSH).
# Запускается на Mac из корня bim-lab-code. Хост — алиас из ~/.ssh/config (cloud/ssh_config.example).
#
#   bash cloud/sync.sh up   gpu                 # код → gpu:~/bim-lab   (без моделей, кэшей, runs/)
#   bash cloud/sync.sh down gpu ch10            # gpu:~/bim-lab/runs/ch10/ → ./runs/ch10/
#   DRY=1 bash cloud/sync.sh up gpu             # показать, что будет передано, ничего не копируя
#
# Правила: веса моделей и датасеты HF скачиваются НА ИНСТАНСЕ (быстрый канал ЦОД), а не через ноутбук;
# секреты (.env) не копируются никогда; удалённые файлы на инстансе sync up не трогает (без --delete),
# чтобы случайно не стереть результаты обучения.
set -euo pipefail

MODE="${1:?up|down}"
HOST="${2:?алиас хоста из ~/.ssh/config, например gpu}"
REMOTE_DIR="${REMOTE_DIR:-bim-lab}"
OPTS=(-az --human-readable --info=stats1,progress2 --partial)
[ "${DRY:-0}" = "1" ] && OPTS+=(--dry-run --itemize-changes)

EXCLUDES=(
  --exclude '.git/' --exclude '.venv/' --exclude '__pycache__/' --exclude '*.pyc'
  --exclude '.pytest_cache/' --exclude '.mypy_cache/' --exclude '.DS_Store'
  --exclude 'runs/' --exclude 'mlruns/' --exclude '.dvc/cache/'
  --exclude '*.safetensors' --exclude '*.bin' --exclude '*.gguf' --exclude '*.onnx' --exclude '*.engine' --exclude '*.plan'
  --exclude '.env' --exclude '*.env' --exclude 'secrets/' --exclude '*.pem' --exclude 'id_*'
)

# rsync на macOS из коробки старый (openrsync/2.6.9) и не знает --info; тогда — без прогресса
if ! rsync --help 2>&1 | grep -q -- '--info'; then
  OPTS=(-az --human-readable --partial); [ "${DRY:-0}" = "1" ] && OPTS+=(--dry-run -v)
fi

case "$MODE" in
  up)
    echo "код → ${HOST}:~/${REMOTE_DIR}/"
    rsync "${OPTS[@]}" "${EXCLUDES[@]}" ./ "${HOST}:${REMOTE_DIR}/"
    ;;
  down)
    SUB="${3:-}"
    echo "результаты ${HOST}:~/${REMOTE_DIR}/runs/${SUB} → ./runs/${SUB}"
    mkdir -p "runs/${SUB}"
    # веса чекпойнтов можно исключить: EXCLUDE_WEIGHTS=1 (скачать только метрики, логи, адаптеры LoRA)
    EXTRA=()
    [ "${EXCLUDE_WEIGHTS:-0}" = "1" ] && EXTRA=(--exclude '*.safetensors' --exclude '*.bin' --exclude 'checkpoint-*/')
    rsync "${OPTS[@]}" "${EXTRA[@]+"${EXTRA[@]}"}" "${HOST}:${REMOTE_DIR}/runs/${SUB}/" "runs/${SUB}/"
    ;;
  *) echo "режим: up | down"; exit 1 ;;
esac
