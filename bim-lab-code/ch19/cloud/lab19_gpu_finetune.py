"""Лаб 19.4-GPU. Тот же классификатор на большем энкодере в облаке: bf16, bitsandbytes 8/4 бит + LoRA, Accelerate.

НЕ ЗАПУСКАЛСЯ в этом курсе на GPU: нужен GPU NVIDIA (bitsandbytes и bf16-вычисления — CUDA, CC >= 8.0).
Без CUDA скрипт сам переходит в режим --cpu-smoke: rubert-tiny2 + LoRA на CPU (без bnb) — проверка той же
логики (PEFT, Trainer, сохранение) на Mac, с настоящими цифрами.

На инстансе (после python cloud/gpu_preflight.py --profile pytorch):
    python ch19/cloud/lab19_gpu_finetune.py --mode full                     # USER-bge-m3, bf16, все веса
    python ch19/cloud/lab19_gpu_finetune.py --mode lora                     # bf16 база заморожена + LoRA
    python ch19/cloud/lab19_gpu_finetune.py --mode qlora                    # NF4 база + LoRA (bitsandbytes)
    accelerate launch --config_file ch19/cloud/accelerate_2gpu.yaml ch19/cloud/lab19_gpu_finetune.py --mode full
На Mac:
    python ch19/cloud/lab19_gpu_finetune.py --cpu-smoke
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bimai.hf import BASE_MODEL, BASE_REVISION, RUNS, quiet  # noqa: E402
from bimai.hf.train import TrainConfig, evaluate_split, save_classifier, train_trainer  # noqa: E402

GPU_MODEL = "deepvk/USER-bge-m3"                                  # XLM-R large, 359 млн параметров, 1.44 ГБ fp32
GPU_REVISION = "0cc6cfe48e260fb0474c753087a69369e88709ae"         # закреплённый коммит (проверен 2026-12-22)
ALT_MODEL, ALT_REVISION = "deepvk/USER-base", "e8446472f6024df155a04b2f0911b6044cabc51f"   # 124 млн, если VRAM мало


def lora_config(r: int = 16):
    from peft import LoraConfig, TaskType

    # SEQ_CLS: PEFT сам добавляет голову classifier в modules_to_save (она учится целиком и сохраняется с адаптером)
    return LoraConfig(task_type=TaskType.SEQ_CLS, r=r, lora_alpha=2 * r, lora_dropout=0.1,
                      target_modules=["query", "key", "value", "dense"])


def bnb_config(bits: int):
    import torch
    from transformers import BitsAndBytesConfig

    if bits == 8:
        return BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=["classifier", "pooler"])
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["classifier", "pooler"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "lora", "qlora", "int8-lora"], default="full")
    ap.add_argument("--model", default=GPU_MODEL)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--cpu-smoke", action="store_true", help="rubert-tiny2 + LoRA на CPU (логика без GPU)")
    a = ap.parse_args()
    quiet()
    import torch

    smoke = a.cpu_smoke or not torch.cuda.is_available()
    if smoke:
        print("CUDA нет → режим --cpu-smoke: rubert-tiny2 + LoRA на CPU; bitsandbytes и bf16 пропущены.")
        cfg = TrainConfig(model=BASE_MODEL, revision=BASE_REVISION, device="cpu", lr=1e-3, epochs=8)
        q, peft = None, lora_config(r=8)
        print("на GPU для --mode qlora было бы:", bnb_config.__name__ + "(4) →",
              "BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, "
              "bnb_4bit_compute_dtype=bfloat16, llm_int8_skip_modules=['classifier', 'pooler'])")
        out = RUNS / "intent-classifier-lora-cpu"
    else:
        cc = torch.cuda.get_device_capability()
        bf16 = cc >= (8, 0)
        print(f"GPU: {torch.cuda.get_device_name()} CC {cc[0]}.{cc[1]}, bf16={'да' if bf16 else 'нет → fp16'}")
        rev = a.revision or (GPU_REVISION if a.model == GPU_MODEL else ALT_REVISION if a.model == ALT_MODEL else None)
        lr = {"full": 2e-5, "lora": 2e-4, "qlora": 2e-4, "int8-lora": 2e-4}[a.mode]
        cfg = TrainConfig(model=a.model, revision=rev, device="cuda", bf16=bf16, fp16=not bf16, lr=lr, epochs=6,
                          batch_size=32, max_length=64)
        q = bnb_config(4) if a.mode == "qlora" else bnb_config(8) if a.mode == "int8-lora" else None
        peft = lora_config() if a.mode != "full" else None
        out = RUNS / f"intent-classifier-{a.model.split('/')[-1].lower()}-{a.mode}"
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model, tok, dsd, best = train_trainer(cfg, out, report_to="tensorboard", quantization_config=q, peft_config=peft)
    test = evaluate_split(model, tok, dsd["test"])
    mem = f", пик VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB" if not smoke else ""
    print(f"TEST macro-F1 {test['macro_f1']:.4f}, accuracy {test['accuracy']:.4f}; "
          f"{time.perf_counter() - t0:.0f} с{mem}")
    if peft is not None:
        adapter_dir = out / "adapter"
        model.save_pretrained(adapter_dir)                 # только адаптер + голова: единицы МБ
        size = sum(p.stat().st_size for p in adapter_dir.iterdir()) / 1e6
        print(f"адаптер: {sorted(p.name for p in adapter_dir.iterdir())}, {size:.1f} МБ")
        if q is None:
            model = model.merge_and_unload()               # слияние: обычная модель для ONNX/Triton
    if q is None:
        save_classifier(model, tok, out, cfg, {**best, **{f"test_{k}": v for k, v in test.items()
                                                          if not k.startswith("_")}}, dsd=dsd,
                        extra={"loop": f"trainer+{a.mode if not smoke else 'lora-cpu'}"})
        print(f"сохранено: {out}")


if __name__ == "__main__":
    main()
