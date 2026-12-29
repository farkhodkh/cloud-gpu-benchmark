#!/usr/bin/env bash
# ch20/cloud/run_triton_gpu.sh — лаба 20.5 на облачном GPU NVIDIA. НЕ ЗАПУСКАЛСЯ в курсе: нужен GPU NVIDIA.
# Предусловия: код курса и runs/ch21/onnx (лабы 21.1, 21.3 шаг A) — на инстансе.
#   bash ch20/cloud/run_triton_gpu.sh
set -euo pipefail
python3 cloud/gpu_preflight.py --profile triton   # драйвер ≥ 580, CC ≥ 7.5, Docker + NVIDIA runtime
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv

# 1) engine для Triton: собираем trtexec ИЗ ОБРАЗА TRITON. В NGC 26.11 TensorRT в tritonserver — 11.5.0.61,
#    а в tensorrt:26.11-py3 (лаба 21.3) — 11.5.0.46; engine с другим номером сборки Triton может не загрузить.
TRITON_IMG=nvcr.io/nvidia/tritonserver:26.11-py3
docker run --rm --gpus all -v "$PWD":/w -w /w "$TRITON_IMG" bash -c 'echo "TensorRT в образе Triton: $TRT_VERSION";
  trtexec --onnx=runs/ch21/onnx/reranker.fp16.mo.onnx \
    --minShapes=input_ids:1x8,attention_mask:1x8 --optShapes=input_ids:20x128,attention_mask:20x128 \
    --maxShapes=input_ids:64x512,attention_mask:64x512 \
    --saveEngine=runs/ch21/trt/reranker.fp16.triton.plan --timingCacheFile=runs/ch21/trt/timing.triton.cache \
    --skipInference 2>&1 | tail -3'

# 2) репозиторий: CPU-часть как на Mac + GPU-модели
python3 -m bimai.trt.triton_repo --gpu

# 3) стек: Triton с GPU + шлюз + Prometheus + DCGM exporter
docker compose -f triton-server/compose.yaml -f triton-server/compose.gpu.yaml up -d --build
until curl -sf localhost:8000/v2/health/ready; do sleep 2; done; echo " Triton ready"
curl -s localhost:8000/v2/repository/index -X POST -d '{}' | python3 -m json.tool | grep -E '"name"|"state"'

# 4) бенчмарк: ONNX Runtime CPU vs ORT+TensorRT EP vs TensorRT engine; утилизация GPU пишется параллельно
nvidia-smi dmon -s um -d 1 -o T > runs/ch20/dmon.log &  DMON=$!
python3 ch20/lab20_5_gpu_bench.py
kill $DMON
python3 -m bimai.trt.report runs/ch21/results --out runs/ch21/BENCHMARK.md

# 5) метрики GPU в Prometheus: nv_gpu_utilization (Triton) и DCGM_FI_DEV_GPU_UTIL (DCGM exporter)
curl -s 'localhost:9090/api/v1/query?query=avg_over_time(nv_gpu_utilization[5m])'; echo
curl -s localhost:9400/metrics | grep -E '^DCGM_FI_DEV_GPU_UTIL|^DCGM_FI_DEV_FB_USED' | head

# 6) остановка (и затем ОБЯЗАТЕЛЬНО остановить/удалить инстанс у провайдера — см. 00-облачный-GPU-стенд.md)
docker compose -f triton-server/compose.yaml -f triton-server/compose.gpu.yaml down
