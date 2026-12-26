docker --version
docker run --rm pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel \
  python -c "import torch; print('torch', torch.__version__, '| cuda', torch.version.cuda, '| cudnn', torch.backends.cudnn.version())" >> versions_gpu.txt
cat versions_gpu.txt
PRETTY_NAME="Ubuntu 26.04.1 LTS"
Docker version 29.10.2, build 57d3ebd
name, driver_version, memory.total [MiB]
NVIDIA GeForce RTX 4090, 620.70.10, 24564 MiB

==========
== CUDA ==
==========

CUDA Version 12.4.1

Container image Copyright (c) 2016-2023, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

This container image and its contents are governed by the NVIDIA Deep Learning Container License.
By pulling and using the container, you accept the terms and conditions of this license:
https://developer.nvidia.com/ngc/nvidia-deep-learning-container-license

A copy of this license is made available in this container at /NGC-DL-CONTAINER-LICENSE for your convenience.

torch 2.5.1+cu124 | cuda 12.4 | cudnn 90100


# Проект 2: Бенчмарк инференса на GPU

## Стенд (зафиксирован 26.12.2026)

| Параметр | Значение |
|---|---|
| Провайдер | Selectel, Cloud GPU |
| Имя сервера | kylee |
| Публичный IP | 176.53.236.71 |
| Регион | Selectel (RU) |
| GPU | 1 × NVIDIA GeForce RTX 4090, 24 564 MiB VRAM |
| CPU | 12 vCPU |
| RAM | 64 ГБ |
| Диск | 100 ГБ Быстрый v2 SSD (16 000 IOPS) |
| ОС | Ubuntu 26.04, образ «Driver 620 Open Docker» |
| Драйвер NVIDIA | 620.70.10 (KMD 620.70.10, CUDA UMD 13.5) |
| Persistence Mode | On |
| Docker | 29.10.2, build 57d3ebd |
| Контейнер | pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel |
| PyTorch | 2.5.1+cu124, CUDA 12.4.1 (контейнер) |
| Ключ доступа | SSH Ed25519 (`id_ed25519`), вход root без пароля |
| Сеть | публичный IP напрямую, без приватной сети и роутера |
| Стоимость | ~114,6 ₽/час (GPU 75,4 + vCPU 12,09 + RAM 23,44 + SSD 3,32) |

## Проверки стенда (26.12.2026)

- `nvidia-smi` на хосте: GPU 0, RTX 4090, 31 °C, P8, 11 Вт, процессов нет — OK
- `nvidia-smi` внутри контейнера (`--gpus all`): та же карта — OK
- `torch.cuda.is_available()` → True, `get_device_name(0)` → NVIDIA GeForce RTX 4090 — OK
- Матричное умножение 4096×4096 на CUDA: `GPU compute OK: True` — OK

## Методика честности

В отчёты проекта включаются только собственные измерения на этом стенде
с указанием железа, версий ПО и даты. Неизмеренное помечается
«не измерено» вместо выдуманных цифр.

## Планы

- [ ] Установить vLLM (глава 11)
- [ ] Замер TTFT/TPOT на модели Qwen3 (размер согласовать с 24 ГБ VRAM)
- [ ] Сравнение FP16 vs AWQ/FP8
- [ ] `bench.py` и сводная таблица результатов
