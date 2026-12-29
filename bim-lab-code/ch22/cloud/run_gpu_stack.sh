#!/usr/bin/env bash
# ch22/cloud/run_gpu_stack.sh — лаба 22.7 на облачной VM с GPU NVIDIA (НЕ ЗАПУСКАЛОСЬ в курсе: нужен GPU NVIDIA).
# Запускать НА ИНСТАНСЕ из корня bim-lab-code после `bash cloud/sync.sh up gpu ch22` (код + runs/ch22/serving).
#   GRAFANA_ADMIN_PASSWORD=$(openssl rand -hex 16) bash ch22/cloud/run_gpu_stack.sh            # Triton GPU + DCGM
#   WITH_LLM=1 GRAFANA_ADMIN_PASSWORD=... bash ch22/cloud/run_gpu_stack.sh                       # + vLLM Qwen3-8B
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${GRAFANA_ADMIN_PASSWORD:?задайте GRAFANA_ADMIN_PASSWORD (не печатайте его)}"
export GRAFANA_ADMIN_PASSWORD
PY=${PY:-python3}
CF=(-f mlops/stack/compose.yaml -f mlops/stack/compose.gpu.yaml)
[[ "${WITH_LLM:-0}" == 1 ]] && CF+=(--profile llm)

python3 cloud/gpu_preflight.py --profile triton

# 1) Модель: пакеты версий уже в runs/ch22/serving (синхронизированы с Mac). Перепишем config.pbtxt на KIND_GPU,
#    без вызова Triton (он ещё не запущен), версии берём из текущего routing.json.
STABLE=$($PY -c 'import json;print(json.load(open("runs/ch22/serving/routing.json"))["stable"])')
$PY - "$STABLE" <<'PY'
import sys; from pathlib import Path
from mlops.deploy import write_config
write_config(Path("runs/ch22/serving/triton_repo"), [sys.argv[1]], kind="KIND_GPU")
PY

# 2) Стек
docker compose "${CF[@]}" up -d --build --wait
# Triton в explicit-режиме: загрузить модель (версии — из version_policy в config.pbtxt) и дождаться READY
curl -sf -X POST localhost:8100/v2/repository/models/intent_classifier/load
curl -sf localhost:8100/v2/models/intent_classifier/ready && echo "intent_classifier READY на GPU"

# 3) Нагрузка и проверки
$PY - <<'PY'
import httpx, json, time
c = httpx.Client(base_url="http://127.0.0.1:8095", timeout=10)
rows = [json.loads(x) for x in open("bimai/data/intents/intents.jsonl", encoding="utf-8")]
texts = [r["text"] for r in rows if r["split"] == "test"]
t0 = time.time()
for t in texts * 4:
    c.post("/classify", json={"text": t})
print(f"{len(texts)*4} запросов за {time.time()-t0:.1f} с; версия:", c.get("/version").json())
PY
sleep 15
for q in 'DCGM_FI_DEV_GPU_UTIL' 'DCGM_FI_DEV_FB_USED' 'triton:compute_ms:avg1m' 'intent:latency_p95:rate1m'; do
  echo "== $q"; curl -sG localhost:9095/api/v1/query --data-urlencode "query=$q" | $PY -c \
    'import json,sys; [print(" ", r["metric"].get("gpu", r["metric"].get("model_version","")), r["value"][1]) for r in json.load(sys.stdin)["data"]["result"]]'
done
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv
if [[ "${WITH_LLM:-0}" == 1 ]]; then
  curl -s localhost:8000/v1/models | $PY -m json.tool | head -12
fi
echo "Готово. Остановка: docker compose ${CF[*]} down -v; затем stop/terminate инстанса (Лаб 00.1)."
