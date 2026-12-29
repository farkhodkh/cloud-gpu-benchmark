#!/usr/bin/env bash
# cloud/idle_shutdown.sh — остановить облачный GPU-инстанс, если он простаивает N минут.
# Запускается НА ИНСТАНСЕ (не на Mac). В курсе не запускался: нужен облачный GPU NVIDIA.
#
# «Простой» = загрузка всех GPU < GPU_UTIL_MAX % И нет SSH-сессий И нет процессов на GPU.
# Когда простой длится IDLE_MINUTES подряд, выполняется действие провайдера (PROVIDER):
#   runpod  — runpodctl pod stop "$RUNPOD_POD_ID"        (env задаёт Runpod; volume disk останется и тарифицируется)
#   vastai  — vastai stop instance "$CONTAINER_ID"      (env и ключ CONTAINER_API_KEY задаёт Vast.ai; диск тарифицируется)
#   nebius  — nebius compute instance stop --id <id из metadata>   (нужен сервисный аккаунт с ролью
#             compute.instance-power-operator; `shutdown` изнутри ОС биллинг Nebius НЕ останавливает)
#   lambda  — у Lambda нет «stop», только terminate: удаляет инстанс и корневой диск. Нужны LAMBDA_API_KEY
#             и LAMBDA_INSTANCE_ID; включайте, только если всё ценное лежит на Filesystem или в git.
#   command — выполнить IDLE_COMMAND (своё действие).
# По умолчанию DRY_RUN=1: скрипт только пишет в лог, что сделал бы. Боевой режим — DRY_RUN=0.
#
#   PROVIDER=vastai IDLE_MINUTES=30 DRY_RUN=0 nohup bash cloud/idle_shutdown.sh >> ~/idle.log 2>&1 &
#   (на VM с systemd — см. cloud/idle-shutdown.service)
set -euo pipefail

PROVIDER="${PROVIDER:-none}"
IDLE_MINUTES="${IDLE_MINUTES:-30}"
GPU_UTIL_MAX="${GPU_UTIL_MAX:-5}"
CHECK_SECONDS="${CHECK_SECONDS:-60}"
DRY_RUN="${DRY_RUN:-1}"
ONCE="${ONCE:-0}"                       # ONCE=1 — одна проверка и выход (для отладки)

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) idle_shutdown: $*"; }

gpu_util_max() {   # максимальная загрузка среди всех GPU, целое; 100, если nvidia-smi недоступен (не гасим вслепую)
  if ! command -v nvidia-smi >/dev/null 2>&1; then echo 100; return; fi
  nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
    | awk 'BEGIN{m=0} {gsub(/ /,""); if ($1+0>m) m=$1+0} END{print m}'
}

gpu_procs() {      # число вычислительных процессов на GPU (обучение, vLLM, Triton)
  command -v nvidia-smi >/dev/null 2>&1 || { echo 0; return; }
  nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c . || true
}

ssh_sessions() {   # активные TCP-сессии на порт 22 (включая туннели VS Code / Jupyter)
  if command -v ss >/dev/null 2>&1; then
    ss -Htn state established '( sport = :22 )' 2>/dev/null | grep -c . || true
  else
    who | grep -c . || true
  fi
}

stop_instance() {
  local cmd
  case "$PROVIDER" in
    runpod)  cmd=(runpodctl pod stop "${RUNPOD_POD_ID:?RUNPOD_POD_ID не задан}") ;;
    vastai)  cmd=(vastai stop instance "${CONTAINER_ID:?CONTAINER_ID не задан}"
                  --api-key "${CONTAINER_API_KEY:?CONTAINER_API_KEY не задан}") ;;
    nebius)  local id
             id=$(curl -fsS -H "Metadata: true" "http://metadata.nebius.internal/v1/instance-data/id")
             cmd=(nebius compute instance stop --id "$id") ;;
    lambda)  cmd=(curl -fsS -X POST "https://cloud.lambda.com/api/v1/instance-operations/terminate"
                  -H "Authorization: Bearer ${LAMBDA_API_KEY:?LAMBDA_API_KEY не задан}"
                  -H "Content-Type: application/json"
                  -d "{\"instance_ids\": [\"${LAMBDA_INSTANCE_ID:?LAMBDA_INSTANCE_ID не задан}\"]}") ;;
    command) cmd=(bash -c "${IDLE_COMMAND:?IDLE_COMMAND не задан}") ;;
    *)       log "PROVIDER=$PROVIDER: действие не задано — только лог"; return 0 ;;
  esac
  if [ "$DRY_RUN" = "1" ]; then
    local shown="${cmd[*]}"                       # ключи в лог не пишем
    for secret in "${LAMBDA_API_KEY:-}" "${CONTAINER_API_KEY:-}"; do
      if [ -n "$secret" ]; then shown="${shown//"$secret"/***}"; fi
    done
    log "DRY_RUN: выполнил бы: $shown"
  else
    log "останавливаю: PROVIDER=$PROVIDER"
    "${cmd[@]}"
  fi
}

idle=0
log "старт: PROVIDER=$PROVIDER IDLE_MINUTES=$IDLE_MINUTES GPU_UTIL_MAX=$GPU_UTIL_MAX DRY_RUN=$DRY_RUN"
while true; do
  util=$(gpu_util_max); procs=$(gpu_procs); sess=$(ssh_sessions)
  if [ "$util" -lt "$GPU_UTIL_MAX" ] && [ "$procs" -eq 0 ] && [ "$sess" -eq 0 ]; then
    idle=$((idle + CHECK_SECONDS))
  else
    idle=0
  fi
  log "gpu_util=${util}% gpu_procs=${procs} ssh=${sess} простой=$((idle / 60)) мин из ${IDLE_MINUTES}"
  if [ "$idle" -gt 0 ] && [ "$idle" -ge $((IDLE_MINUTES * 60)) ]; then
    stop_instance
    if [ "$DRY_RUN" = "1" ]; then idle=0; else exit 0; fi
  fi
  if [ "$ONCE" = "1" ]; then exit 0; fi
  sleep "$CHECK_SECONDS"
done
