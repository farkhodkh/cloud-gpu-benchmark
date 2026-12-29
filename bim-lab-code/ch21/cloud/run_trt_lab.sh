#!/usr/bin/env bash
# ch21/cloud/run_trt_lab.sh — лаба 21.3 на облачном GPU (НЕ ЗАПУСКАЛСЯ в курсе: нужен GPU NVIDIA).
# Запускать на инстансе из корня bim-lab-code (код и runs/ch21/onnx скопированы с Mac через rsync).
#   bash ch21/cloud/run_trt_lab.sh
set -euo pipefail
IMG=nvcr.io/nvidia/tensorrt:26.11-py3          # TensorRT 11.5.0, CUDA 13.5, Ubuntu 24.04, Python 3.12

python3 cloud/gpu_preflight.py --profile tensorrt   # драйвер ≥ 580, CC ≥ 7.5, Docker + NVIDIA runtime
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv

docker run --rm --gpus all --ipc=host -v "$PWD":/workspace -w /workspace "$IMG" bash -c '
  set -e
  pip install -q "transformers>=5" scipy pydantic cuda-python "nvidia-modelopt[onnx]"
  # 1) FP16 / INT8 / FP8 ONNX (если не подготовлены на Mac); калибровка на GPU быстрее
  [ -f runs/ch21/onnx/reranker.fp16.mo.onnx ] || python3 ch21/lab21_3a_modelopt.py --modes fp16,int8,fp8
  # 2) engine через Python API + точность + бенчмарк
  python3 ch21/lab21_3_trt_build.py
  # 3) то же через trtexec + послойный профиль
  bash ch21/cloud/trtexec_reranker.sh
'
# отчёт можно собрать и здесь, и на Mac после rsync runs/ch21/results обратно
python3 -m bimai.trt.report runs/ch21/results --out runs/ch21/BENCHMARK.md || true
