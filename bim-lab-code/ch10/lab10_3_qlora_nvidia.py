# ch10/lab10_3_qlora_nvidia.py
"""Лаб 10.3. QLoRA на GPU NVIDIA (Qwen3-8B, 4-bit NF4) → слияние адаптера → экспорт для vLLM.

НЕ ЗАПУСКАЛСЯ в этом курсе: нужен GPU NVIDIA и bitsandbytes (CUDA). На Mac/CPU скрипт
печатает конфигурацию и оценку памяти (режим --dry-run включается сам) и выходит.

    pip install -U "bitsandbytes>=0.49" peft trl              # на машине с CUDA
    python ch10/lab10_3_qlora_nvidia.py --model Qwen/Qwen3-8B --steps 600
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json

import torch

from bimai.ft.train_lora import TrainCfg, train


def merge_and_export(base_id: str, adapter_dir: str, out_dir: str) -> None:
    """Слить LoRA в веса базы: W' = W + (alpha/r)·B·A. База грузится в bf16, НЕ в 4 бит:
    слияние с квантованной базой дало бы веса с ошибкой квантизации."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.bfloat16, device_map="auto")
    merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    merged.save_pretrained(out_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(base_id).save_pretrained(out_dir)
    print("слитая модель:", out_dir)


def vram_estimate(n_params_b: float, hidden: int, layers: int, inter: int, vocab: int,
                  r: int = 16, seq: int = 512, batch: int = 8) -> dict[str, float]:
    """Грубая оценка пика памяти QLoRA, ГБ (с activation checkpointing):
    веса 4 бит ≈ 0.53 байт/параметр (NF4 + масштабы); LoRA-веса bf16 + градиенты + 2 момента 8-bit Adam;
    активации = входы слоёв (checkpoints) + пересчёт одного слоя + логиты fp32 (B·S·V·4 — часто главный пункт)."""
    weights = n_params_b * 0.53
    lora = 0.004 * n_params_b * r / 16 * (2 + 2 + 2)
    ckpt = batch * seq * hidden * 2 * layers / 1e9
    layer = batch * seq * inter * 2 * 4 / 1e9
    logits = batch * seq * vocab * 4 / 1e9
    total = weights + lora + ckpt + layer + logits + 1.5                     # +1.5 ГБ: CUDA-контекст, буферы
    return {"weights": weights, "lora+opt": lora, "checkpoints": ckpt, "layer": layer, "logits": logits,
            "total": total}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--out", default="runs/ch10/qlora-qwen3-8b")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = TrainCfg(model_id=a.model, out_dir=a.out, max_steps=a.steps, qlora=True, batch_size=8,
                   grad_accum=2, lr=1e-4, r=16, alpha=32, n_synth=2000, max_length=512)
    print("TrainCfg:", json.dumps(cfg.__dict__, ensure_ascii=False))
    # размеры Qwen3-8B из config.json: hidden 4096, 36 слоёв, intermediate 12288, словарь 151936
    est = vram_estimate(8.19, 4096, 36, 12288, 151936, r=16, seq=512, batch=8)
    print("оценка VRAM для Qwen3-8B, ГБ:", {k: round(v, 1) for k, v in est.items()})
    print("BitsAndBytesConfig: load_in_4bit=True, bnb_4bit_quant_type='nf4', "
          "bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16")
    if a.dry_run or not torch.cuda.is_available():
        print("\nGPU NVIDIA не найден → только конфигурация (обучение и слияние не запускались).")
        return
    info = train(cfg)
    print({k: v for k, v in info.items() if k != "cfg"})
    merge_and_export(a.model, a.out, a.out + "-merged")


if __name__ == "__main__":
    main()
