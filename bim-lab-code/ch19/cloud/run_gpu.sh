#!/usr/bin/env bash
# ch19/cloud/run_gpu.sh — НЕ ЗАПУСКАЛСЯ в этом курсе: нужен облачный инстанс NVIDIA (гл. 00).
# Запуск в контейнере образа курса (cloud/Dockerfile.cuda-pytorch) из корня bim-lab: bash ch19/cloud/run_gpu.sh
set -euo pipefail
export HF_HOME=${HF_HOME:-/workspace/hf}           # кэш моделей на постоянном томе: второй запуск без скачивания
export TOKENIZERS_PARALLELISM=false
python cloud/gpu_preflight.py --profile pytorch    # код выхода 0 — можно работать
python cloud/gpu_preflight.py --profile qlora || echo "qlora-профиль не прошёл: режим qlora пропустите"
# окружение: образ курса cloud/Dockerfile.cuda-pytorch (llm.txt + bitsandbytes 0.51.0 + onnxruntime-gpu); проверка:
python -c "import torch, transformers, accelerate, peft, bitsandbytes; print(torch.__version__, torch.version.cuda, transformers.__version__, peft.__version__, bitsandbytes.__version__)"
python -m bimai.ds.prepare --out runs/ch17/prepared
# 1) та же модель, что на Mac, но на GPU (секунды вместо минуты)
python -m bimai.hf.train --device cuda --bf16 --out runs/ch19/intent-classifier-gpu-tiny
# 2) большой энкодер: все веса в bf16, затем LoRA и QLoRA
python ch19/cloud/lab19_gpu_finetune.py --mode full
python ch19/cloud/lab19_gpu_finetune.py --mode lora
python ch19/cloud/lab19_gpu_finetune.py --mode qlora
# 3) свой цикл на Accelerate, 2 GPU (если инстанс с двумя картами)
if [ "$(nvidia-smi -L | wc -l)" -ge 2 ]; then
  accelerate launch --config_file ch19/cloud/accelerate_2gpu.yaml -m bimai.hf.train --loop accelerate \
    --device cuda --bf16 --model deepvk/USER-bge-m3 --revision 0cc6cfe48e260fb0474c753087a69369e88709ae \
    --lr 2e-5 --out runs/ch19/intent-classifier-ddp
fi
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
