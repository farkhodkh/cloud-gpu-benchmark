#!/usr/bin/env bash
# ch21/cloud/trtexec_reranker.sh — trtexec для реранкера (TensorRT 11.x). НЕ ЗАПУСКАЛСЯ: нужен GPU NVIDIA.
# Внутри nvcr.io/nvidia/tensorrt:26.11-py3 (trtexec в /usr/src/tensorrt/bin или в PATH).
# В TensorRT 11 флагов --fp16/--int8/--fp8/--best нет: точность задаёт ONNX (ModelOpt AutoCast / Q-DQ).
set -euo pipefail
command -v trtexec >/dev/null || export PATH=$PATH:/usr/src/tensorrt/bin
D=runs/ch21/onnx; T=runs/ch21/trt; mkdir -p $T
SHAPES="--minShapes=input_ids:1x8,attention_mask:1x8 \
        --optShapes=input_ids:20x128,attention_mask:20x128 \
        --maxShapes=input_ids:64x512,attention_mask:64x512"

for v in fp32 fp16.mo int8.mo; do
  [ -f $D/reranker.$v.onnx ] || continue
  # сборка: профиль форм, кэш тактик, детальная информация о слоях для инспектора
  trtexec --onnx=$D/reranker.$v.onnx $SHAPES \
          --saveEngine=$T/reranker.$v.trtexec.plan \
          --timingCacheFile=$T/timing.trtexec.cache \
          --profilingVerbosity=detailed \
          --exportLayerInfo=$T/layers.$v.json \
          --skipInference 2>&1 | tail -3
  # бенчмарк в рабочей точке: 20 пар × 128 токенов; затем послойный профиль отдельным прогоном
  trtexec --loadEngine=$T/reranker.$v.trtexec.plan --shapes=input_ids:20x128,attention_mask:20x128 \
          --warmUp=500 --duration=10 \
          --dumpProfile --exportProfile=$T/profile.$v.json --exportTimes=$T/times.$v.json \
          2>&1 | grep -E "Throughput|Latency|GPU Compute Time" | head -6
done

# Nsight Systems: таймлайн CUDA-ядер и копий (если nsys установлен в контейнере/на хосте).
# Открыть .nsys-rep на Mac в Nsight Systems GUI.
if command -v nsys >/dev/null; then
  nsys profile -o $T/trt_fp16 --force-overwrite true \
    trtexec --loadEngine=$T/reranker.fp16.mo.trtexec.plan --shapes=input_ids:20x128,attention_mask:20x128 \
            --duration=3 --warmUp=200
fi
