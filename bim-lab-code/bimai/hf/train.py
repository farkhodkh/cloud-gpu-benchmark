"""Дообучение энкодера под классификацию намерений: Trainer и тот же рецепт в своём цикле на Accelerate.

    python -m bimai.hf.train                          # Trainer, CPU, rubert-tiny2 → runs/ch19/intent-classifier
    python -m bimai.hf.train --loop accelerate --out runs/ch19/intent-classifier-acc
    python -m bimai.hf.train --model deepvk/USER-base --revision <commit> --bf16 --device cuda   # облако, гл. 19 GPU

Рецепт один (TrainConfig): AdamW, линейный warmup → decay, отбор лучшей эпохи по macro-F1 на validation,
ранняя остановка, итоговая оценка на test один раз. Метки — порядок bimai.ds.schema.INTENTS.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from bimai.ds.schema import ID2LABEL, INTENTS, LABEL2ID
from bimai.hf import BASE_MODEL, BASE_REVISION, CH17_BASELINE_MACRO_F1, CLASSIFIER_DIR, SEED


@dataclass
class TrainConfig:
    model: str = BASE_MODEL
    revision: str | None = BASE_REVISION
    max_length: int = 64
    lr: float = 1e-4
    epochs: int = 8
    batch_size: int = 32
    grad_accum: int = 1
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    patience: int = 2                 # ранняя остановка: эпох без улучшения macro-F1 на validation
    seed: int = SEED
    device: str = "cpu"               # cpu | mps | cuda
    bf16: bool = False                # облако: CC >= 8.0
    fp16: bool = False
    deterministic: bool = False       # enable_full_determinism: медленнее, зато бит-в-бит на одной машине
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------- метрики


def macro_f1_acc(y_true, y_pred) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score

    return {"macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=list(range(len(INTENTS))),
                                       zero_division=0)),
            "accuracy": float(accuracy_score(y_true, y_pred))}


def compute_metrics(eval_pred) -> dict[str, float]:
    """Для Trainer: EvalPrediction(predictions=логиты, label_ids=метки)."""
    logits, labels = eval_pred.predictions, eval_pred.label_ids
    return macro_f1_acc(labels, np.argmax(logits, axis=-1))


# ---------------------------------------------------------------- общие куски


def seed_everything(cfg: TrainConfig) -> None:
    from transformers import enable_full_determinism, set_seed

    if cfg.deterministic:
        enable_full_determinism(cfg.seed)     # + torch.use_deterministic_algorithms, CUBLAS_WORKSPACE_CONFIG
    else:
        set_seed(cfg.seed)                    # random, numpy, torch (+cuda)


def load_model_and_tokenizer(cfg: TrainConfig, quantization_config=None):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.model, revision=cfg.revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model, revision=cfg.revision, num_labels=len(INTENTS), id2label=ID2LABEL, label2id=LABEL2ID,
        quantization_config=quantization_config)
    return model, tok


def prepare_data(tok, cfg: TrainConfig):
    from bimai.hf.data import load_intents, tokenize

    dsd = load_intents()
    return dsd, tokenize(dsd, tok, cfg.max_length)


@torch.inference_mode()
def predict_logits(model, tok, texts: list[str], batch_size: int = 64, max_length: int = 64) -> np.ndarray:
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=max_length,
                  return_tensors="pt").to(dev)
        out.append(model(**enc).logits.float().cpu().numpy())
    return np.concatenate(out)


def evaluate_split(model, tok, ds, max_length: int = 64) -> dict:
    texts, labels = list(ds["text"]), np.array(list(ds["label"]))   # datasets 5: ds["col"] — ленивый Column
    logits = predict_logits(model, tok, texts, max_length=max_length)
    pred = logits.argmax(-1)
    m = macro_f1_acc(labels, pred)
    src = np.array(list(ds["source"]))
    for s in sorted(set(src)):
        idx = src == s
        m[f"{s}_accuracy"] = float((pred[idx] == labels[idx]).mean())
        m[f"{s}_n"] = int(idx.sum())
    return {**m, "_logits": logits}


# ---------------------------------------------------------------- 1. Trainer


def train_trainer(cfg: TrainConfig, out_dir: Path, report_to: str | list[str] = "none", log=print,
                  quantization_config=None, peft_config=None):
    """Trainer = готовый цикл: батчи, AdamW + планировщик, eval/save по эпохам, лучший чекпойнт, логгеры.
    quantization_config — BitsAndBytesConfig (только CUDA); peft_config — LoraConfig (адаптеры вместо всех весов)."""
    from transformers import (DataCollatorWithPadding, EarlyStoppingCallback, Trainer, TrainerCallback,
                              TrainingArguments)

    seed_everything(cfg)
    model, tok = load_model_and_tokenizer(cfg, quantization_config=quantization_config)
    if quantization_config is not None:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model)        # LayerNorm в fp32, градиенты на входе, checkpointing
    if peft_config is not None:
        from peft import get_peft_model
        model = get_peft_model(model, peft_config)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        log(f"  LoRA: обучаемых {trainable / 1e6:.2f} млн из {total / 1e6:.2f} млн ({trainable / total:.2%})")
    dsd, tds = prepare_data(tok, cfg)

    class EpochLog(TrainerCallback):
        """Свой колбэк: одна строка на эпоху вместо прогресс-бара."""

        def on_evaluate(self, args, state, control, metrics=None, **kw):
            loss = next((h["loss"] for h in reversed(state.log_history) if "loss" in h), float("nan"))
            log(f"  эпоха {state.epoch:.0f}: train loss {loss:.4f}  val loss {metrics['eval_loss']:.4f}  "
                f"val macro-F1 {metrics['eval_macro_f1']:.4f}  acc {metrics['eval_accuracy']:.4f}")

    args = TrainingArguments(
        output_dir=str(out_dir.parent / f"{out_dir.name}-checkpoints"),   # чекпойнты — не в артефакт
        num_train_epochs=cfg.epochs, learning_rate=cfg.lr, weight_decay=cfg.weight_decay,
        warmup_steps=cfg.warmup_ratio,          # transformers 5: float < 1 = доля шагов (warmup_ratio удалён)
        lr_scheduler_type="linear",
        per_device_train_batch_size=cfg.batch_size, per_device_eval_batch_size=128,
        gradient_accumulation_steps=cfg.grad_accum,
        eval_strategy="epoch", save_strategy="epoch", logging_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="macro_f1", greater_is_better=True,
        save_total_limit=2,                       # лучший + последний; остальные чекпойнты удаляются
        seed=cfg.seed, full_determinism=cfg.deterministic,
        use_cpu=cfg.device == "cpu", bf16=cfg.bf16, fp16=cfg.fp16,
        report_to=report_to, disable_tqdm=True, dataloader_num_workers=0,
    )
    trainer = Trainer(model=model, args=args, train_dataset=tds["train"], eval_dataset=tds["validation"],
                      processing_class=tok, data_collator=DataCollatorWithPadding(tok),
                      compute_metrics=compute_metrics,
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.patience), EpochLog()])
    from transformers.trainer_callback import PrinterCallback
    trainer.remove_callback(PrinterCallback)     # печать словарей логов заменяет наш EpochLog
    t0 = time.perf_counter()
    trainer.train()
    secs = time.perf_counter() - t0
    best = {"best_checkpoint": Path(trainer.state.best_model_checkpoint).name, "best_val_macro_f1": trainer.state.best_metric,
            "epochs_run": trainer.state.epoch, "train_seconds": round(secs, 1)}
    return trainer.model, tok, dsd, best


# ---------------------------------------------------------------- 2. свой цикл на Accelerate


def train_accelerate(cfg: TrainConfig, log=print):
    """Тот же рецепт руками. Accelerator прячет устройство, смешанную точность, накопление градиента и DDP:
    один и тот же код идёт на CPU, MPS, одной GPU и на 8 GPU через `accelerate launch`."""
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from torch.utils.data import DataLoader
    from transformers import DataCollatorWithPadding, get_linear_schedule_with_warmup

    mp = "bf16" if cfg.bf16 else "fp16" if cfg.fp16 else "no"
    acc = Accelerator(cpu=cfg.device == "cpu", mixed_precision=mp, gradient_accumulation_steps=cfg.grad_accum)
    if not acc.is_main_process:          # при `accelerate launch` на N GPU печатает только процесс 0
        log = lambda *a, **k: None       # noqa: E731
    set_seed(cfg.seed)
    model, tok = load_model_and_tokenizer(cfg)
    dsd, tds = prepare_data(tok, cfg)
    coll = DataCollatorWithPadding(tok)
    g = torch.Generator().manual_seed(cfg.seed)
    train_dl = DataLoader(tds["train"], batch_size=cfg.batch_size, shuffle=True, collate_fn=coll, generator=g)
    val_dl = DataLoader(tds["validation"], batch_size=128, collate_fn=coll)

    no_decay = ("bias", "LayerNorm.weight", "layernorm", "norm.weight")
    groups = [{"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
               "weight_decay": cfg.weight_decay},
              {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
               "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=cfg.lr)
    steps = math.ceil(len(train_dl) / cfg.grad_accum) * cfg.epochs
    sched = get_linear_schedule_with_warmup(opt, int(cfg.warmup_ratio * steps), steps)
    model, opt, train_dl, val_dl, sched = acc.prepare(model, opt, train_dl, val_dl, sched)

    best_f1, best_state, best_epoch, bad = -1.0, None, 0, 0
    t0 = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for batch in train_dl:
            with acc.accumulate(model):              # шаг оптимизатора — раз в grad_accum батчей
                loss = model(**batch).loss
                acc.backward(loss)                   # масштабирование лосса для fp16 — внутри
                acc.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
            tot += loss.item() * batch["labels"].size(0); n += batch["labels"].size(0)
        model.eval()
        preds, labels, vloss, vn = [], [], 0.0, 0
        with torch.inference_mode():
            for batch in val_dl:
                outp = model(**batch)
                lg, lb = acc.gather_for_metrics((outp.logits, batch["labels"]))   # со всех процессов, без дублей
                preds.append(lg.argmax(-1).cpu()); labels.append(lb.cpu())
                vloss += outp.loss.item() * lb.size(0); vn += lb.size(0)
        m = macro_f1_acc(torch.cat(labels).numpy(), torch.cat(preds).numpy())
        log(f"  эпоха {epoch}: train loss {tot / n:.4f}  val loss {vloss / vn:.4f}  "
            f"val macro-F1 {m['macro_f1']:.4f}  acc {m['accuracy']:.4f}")
        if m["macro_f1"] > best_f1:
            best_f1, best_epoch, bad = m["macro_f1"], epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in acc.unwrap_model(model).state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                log(f"  ранняя остановка: {cfg.patience} эпохи без улучшения")
                break
    model = acc.unwrap_model(model)
    model.load_state_dict(best_state)                 # «load_best_model_at_end» руками
    best = {"best_epoch": best_epoch, "best_val_macro_f1": best_f1, "epochs_run": epoch,
            "train_seconds": round(time.perf_counter() - t0, 1)}
    return model.cpu(), tok, dsd, best


# ---------------------------------------------------------------- сохранение


def save_classifier(model, tok, out: Path, cfg: TrainConfig, metrics: dict, dsd=None, extra: dict | None = None) -> Path:
    """HF-формат: config.json (+ id2label), model.safetensors, токенизатор, label_map.json, metrics.json, README.md."""
    from bimai.hf.card import write_model_card

    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)                       # safetensors по умолчанию; шардирование — max_shard_size
    tok.save_pretrained(out)
    (out / "label_map.json").write_text(json.dumps(
        {"labels": list(INTENTS), "id2label": {str(k): v for k, v in ID2LABEL.items()}, "label2id": LABEL2ID},
        ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    clean = {k: v for k, v in metrics.items() if not k.startswith("_")}
    payload = {"base_model": cfg.model, "base_revision": cfg.revision, "config": asdict(cfg), "metrics": clean,
               "ch17_baseline_macro_f1": CH17_BASELINE_MACRO_F1, **(extra or {})}
    (out / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    write_model_card(out, cfg, clean, dsd=dsd, extra=extra)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NormaBIM: дообучение классификатора намерений")
    ap.add_argument("--loop", choices=["trainer", "accelerate"], default="trainer")
    ap.add_argument("--out", type=Path, default=CLASSIFIER_DIR)
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--revision", default=None, help="коммит на Hub; по умолчанию — закреплённый для rubert-tiny2")
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-length", type=int, default=64)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--report-to", default="none", help="none | tensorboard | mlflow")
    a = ap.parse_args(argv)
    rev = a.revision or (BASE_REVISION if a.model == BASE_MODEL else None)
    cfg = TrainConfig(model=a.model, revision=rev, device=a.device, epochs=a.epochs, lr=a.lr,
                      batch_size=a.batch_size, grad_accum=a.grad_accum, max_length=a.max_length, bf16=a.bf16)
    if a.loop == "trainer":
        model, tok, dsd, best = train_trainer(cfg, a.out, report_to=a.report_to)
    else:
        model, tok, dsd, best = train_accelerate(cfg)
    if int(os.environ.get("RANK", "0")) != 0:     # multi-GPU: оценивает и сохраняет только процесс 0
        return 0
    test = evaluate_split(model, tok, dsd["test"], cfg.max_length)
    print(f"test macro-F1 {test['macro_f1']:.4f} (гл. 17: {CH17_BASELINE_MACRO_F1}), accuracy {test['accuracy']:.4f}")
    save_classifier(model.cpu(), tok, a.out, cfg, {**best, **{f"test_{k}": v for k, v in test.items() if not k.startswith("_")}}, dsd=dsd,
                    extra={"loop": a.loop})
    print(f"сохранено: {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
