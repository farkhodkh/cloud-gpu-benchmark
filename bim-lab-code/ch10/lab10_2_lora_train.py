# ch10/lab10_2_lora_train.py
"""Лаб 10.2. LoRA SFT Qwen3-0.6B на Mac (MPS/CPU): метрики holdout до → обучение → после."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import time

import torch

from bimai.ft.eval import HEADER, evaluate, fmt_row
from bimai.ft.train_lora import TrainCfg, make_trainer
from bimai.infer.hf_local import HFLocalLLM

OUT = Path("runs/ch10")
OUT.mkdir(parents=True, exist_ok=True)
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
cfg = TrainCfg(max_steps=STEPS, out_dir=str(OUT / "lora-qwen3-0.6b"))
GENERAL = [{"role": "user", "content": "Что такое ленточный фундамент? Ответь одним предложением."}]

trainer, examples = make_trainer(cfg)
tok = trainer.processing_class
print(f"устройство {trainer.args.device}, примеров {len(examples)}, шагов {STEPS}, "
      f"batch {cfg.batch_size}, lr {cfg.lr}, LoRA r={cfg.r} alpha={cfg.alpha}")

# 1. ДО: та же модель с отключённым адаптером = исходная Qwen3-0.6B, тот же короткий промпт
base = HFLocalLLM(model=trainer.model, tokenizer=tok)
with trainer.model.disable_adapter():
    before, _ = evaluate(base)
    general_before = base.chat(GENERAL, max_tokens=60).text

# 2. Обучение
t0 = time.perf_counter()
trainer.train()
train_sec = time.perf_counter() - t0
trainer.model.save_pretrained(cfg.out_dir)
losses = [(h["step"], round(h["loss"], 4)) for h in trainer.state.log_history if "loss" in h]
print(f"\nобучение: {train_sec / 60:.1f} мин, {train_sec / STEPS:.2f} с/шаг")
print("loss по шагам:", losses)

# 3. ПОСЛЕ: тот же промпт, адаптер включён
trainer.model.eval()
tuned = HFLocalLLM(model=trainer.model, tokenizer=tok)
after, rep_after = evaluate(tuned)
general_after = tuned.chat(GENERAL, max_tokens=60).text

ref_path = Path("runs/ch09/llm_few-shot_holdout.json")
print("\n" + HEADER)
print(fmt_row("база, короткий промпт (до)", before))
if ref_path.exists():
    r = json.loads(ref_path.read_text())
    print(f"{'база, промпт гл. 09 + few-shot':34} {r['valid_json']:5.0%} {r['P']:6.3f} {r['R']:6.3f} {r['F1']:6.3f} "
          f"{r['EM']:6.3f} {r['scope_acc']:6.3f} {r['p50_s']:6.2f}     -")
print(fmt_row("LoRA, короткий промпт (после)", after))
print("\nошибки после дообучения:", rep_after.errors)
print("\nобщий вопрос до :", general_before)
print("общий вопрос после:", general_after)
adapter_mb = sum(p.stat().st_size for p in Path(cfg.out_dir).glob("*.safetensors")) / 1e6
print(f"\nадаптер: {adapter_mb:.1f} МБ в {cfg.out_dir}")
(OUT / "lora_result.json").write_text(json.dumps(
    {"before": before, "after": after, "loss": losses, "train_sec": train_sec, "steps": STEPS,
     "device": str(trainer.args.device), "torch": torch.__version__}, ensure_ascii=False, indent=1))
