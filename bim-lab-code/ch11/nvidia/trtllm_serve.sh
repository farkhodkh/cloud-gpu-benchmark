#!/usr/bin/env bash
# ch11/nvidia/trtllm_serve.sh — НЕ ЗАПУСКАЛСЯ в этом курсе: нужен GPU NVIDIA + NVIDIA Container Toolkit.
# TensorRT-LLM: OpenAI-совместимый сервер trtllm-serve в NGC-контейнере. Тег образа сверяйте с каталогом NGC.
set -euo pipefail
TAG="${TAG:-1.4.0rc4}"
docker run --rm -it --ipc=host --gpus all -p 8000:8000 \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v ~/.cache:/root/.cache:rw -v "$(pwd)/ch11/nvidia":/cfg \
  nvcr.io/nvidia/tensorrt-llm/release:${TAG} \
  trtllm-serve Qwen/Qwen3-8B-FP8 \
    --host 0.0.0.0 --port 8000 \
    --backend pytorch \
    --max_seq_len 16384 \
    --config /cfg/trtllm_config.yaml
# Бенчмарк тем же скриптом: python -m bimai.infer.bench --url http://localhost:8000/v1 --model Qwen/Qwen3-8B-FP8
