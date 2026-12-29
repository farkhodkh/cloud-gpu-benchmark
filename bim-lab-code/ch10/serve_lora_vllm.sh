#!/usr/bin/env bash
# ch10/serve_lora_vllm.sh — НЕ ЗАПУСКАЛСЯ в этом курсе: нужен GPU NVIDIA + NVIDIA Container Toolkit.
# Вариант A: база + LoRA-адаптеры без слияния (multi-LoRA: несколько адаптеров на одной базе).
set -euo pipefail
ADAPTERS="$(pwd)/runs/ch10"
docker run --runtime nvidia --gpus all --ipc=host -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v "$ADAPTERS":/adapters \
  vllm/vllm-openai:latest \
  --model Qwen/Qwen3-8B \
  --enable-lora \
  --lora-modules normabim-slots=/adapters/qlora-qwen3-8b \
  --max-lora-rank 16 --max-loras 4 \
  --max-model-len 8192
# Запрос к адаптеру: в поле "model" — имя адаптера:
#   curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
#     -d '{"model":"normabim-slots","messages":[{"role":"user","content":"Жилой дом 9 этажей в Казани"}]}'
# Вариант B: слитая модель (runs/ch10/qlora-qwen3-8b-merged) — как обычная модель: --model /adapters/qlora-qwen3-8b-merged
