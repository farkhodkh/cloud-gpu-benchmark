"""LoRA / QLoRA SFT на датасете «запрос → JSON» (TRL SFTTrainer + PEFT).

Устройство выбирается само:
- CUDA: bf16; с --qlora база грузится в 4 бит (NF4 + double quant, bitsandbytes), оптимизатор paged AdamW 8-bit;
- MPS/CPU: fp32, короткий прогон (на Mac bitsandbytes 4-bit недоступен).

    python -m bimai.ft.train_lora --steps 150 --out runs/ch10/lora-qwen3-0.6b
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from bimai.ft.dataset import build_examples, to_prompt_completion
from bimai.infer.hf_local import pick_device

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass
class TrainCfg:
    model_id: str = "Qwen/Qwen3-0.6B"
    out_dir: str = "runs/ch10/lora-qwen3-0.6b"
    max_steps: int = 200
    lr: float = 2e-4
    batch_size: int = 4
    grad_accum: int = 1
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: list(LORA_TARGETS))
    max_length: int = 384
    n_synth: int = 400
    dev_copies: int = 2
    qlora: bool = False
    seed: int = 0
    logging_steps: int = 10


def load_base(cfg: TrainCfg, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.model_id)
    kw: dict[str, Any] = {}
    if device == "cuda":
        kw["dtype"] = torch.bfloat16
        if cfg.qlora:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
            kw["device_map"] = {"": 0}
    else:
        if cfg.qlora:
            raise SystemExit("QLoRA (bitsandbytes 4-bit) требует GPU NVIDIA; на Mac запускайте без --qlora")
        kw["dtype"] = torch.float32
    model = AutoModelForCausalLM.from_pretrained(cfg.model_id, **kw)
    if cfg.qlora:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    return model, tok


def make_trainer(cfg: TrainCfg, model=None, tok=None):
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    device = pick_device()
    if model is None:
        model, tok = load_base(cfg, device)
    examples = build_examples(cfg.n_synth, cfg.dev_copies, cfg.seed)
    ds = Dataset.from_list(to_prompt_completion(examples, tok))
    peft_cfg = LoraConfig(r=cfg.r, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout,
                          target_modules=cfg.target_modules, task_type="CAUSAL_LM")
    args = SFTConfig(
        output_dir=cfg.out_dir,
        max_steps=cfg.max_steps,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, cfg.max_steps // 20),
        logging_steps=cfg.logging_steps,
        max_length=cfg.max_length,
        completion_only_loss=True,                       # лосс только по JSON-ответу
        bf16=device == "cuda",
        activation_checkpointing=cfg.qlora,              # (бывш. gradient_checkpointing) экономит VRAM ценой ~20–30 % скорости
        optim="paged_adamw_8bit" if cfg.qlora else "adamw_torch",
        save_strategy="no",
        report_to="none",
        seed=cfg.seed,
        dataloader_pin_memory=device == "cuda",
    )
    trainer = SFTTrainer(model=model, args=args, train_dataset=ds, processing_class=tok, peft_config=peft_cfg)
    return trainer, examples


def train(cfg: TrainCfg) -> dict[str, Any]:
    trainer, examples = make_trainer(cfg)
    m = trainer.model
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    total = sum(p.numel() for p in m.parameters())
    t0 = time.perf_counter()
    trainer.train()
    sec = time.perf_counter() - t0
    out = Path(cfg.out_dir)
    trainer.model.save_pretrained(out)                   # только адаптер: ~десятки МБ
    trainer.processing_class.save_pretrained(out)
    losses = [(h["step"], h["loss"]) for h in trainer.state.log_history if "loss" in h]
    info = {"cfg": asdict(cfg), "device": pick_device(), "train_examples": len(examples),
            "trainable_params": trainable, "total_params": total, "train_seconds": sec, "loss": losses}
    (out / "train_log.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=TrainCfg.model_id)
    ap.add_argument("--out", default=TrainCfg.out_dir)
    ap.add_argument("--steps", type=int, default=TrainCfg.max_steps)
    ap.add_argument("--batch", type=int, default=TrainCfg.batch_size)
    ap.add_argument("--lr", type=float, default=TrainCfg.lr)
    ap.add_argument("--r", type=int, default=TrainCfg.r)
    ap.add_argument("--qlora", action="store_true")
    a = ap.parse_args()
    info = train(TrainCfg(model_id=a.model, out_dir=a.out, max_steps=a.steps, batch_size=a.batch,
                          lr=a.lr, r=a.r, alpha=2 * a.r, qlora=a.qlora))
    print(json.dumps({k: v for k, v in info.items() if k != "cfg"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
