#!/usr/bin/env bash
# ch11/nvidia/vllm_serve.sh — НЕ ЗАПУСКАЛСЯ в этом курсе: нужен GPU NVIDIA + NVIDIA Container Toolkit.
# vLLM OpenAI-совместимый сервер с FP8-моделью, prefix caching и ограничением батча.
set -euo pipefail
MODEL="${MODEL:-Qwen/Qwen3-8B-FP8}"        # готовый FP8-чекпойнт; для AWQ: Qwen/Qwen3-8B-AWQ
docker run --runtime nvidia --gpus all --ipc=host -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  --env "HF_TOKEN=${HF_TOKEN:-}" \
  vllm/vllm-openai:latest \
  --model "$MODEL" \
  --served-model-name normabim-llm \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 64 \
  --enable-prefix-caching \
  --kv-cache-dtype fp8
# Варианты:
#   онлайн-квантизация BF16-модели в FP8 при загрузке:  --model Qwen/Qwen3-8B --quantization fp8_per_tensor
#   спекулятивное декодирование n-gram (полезно для JSON, повторяющего запрос):
#     --speculative-config '{"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_min": 2, "prompt_lookup_max": 5}'
#   две GPU:  --tensor-parallel-size 2
# Проверка: curl localhost:8000/v1/models
# Бенчмарк: python -m bimai.infer.bench --url http://localhost:8000/v1 --model normabim-llm --concurrency 1,8,32,64
