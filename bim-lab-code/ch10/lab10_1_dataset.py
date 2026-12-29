# ch10/lab10_1_dataset.py
"""Лаб 10.1. SFT-датасет «запрос → JSON»: состав, проверка утечки holdout, токенизация и маска лосса."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import collections
import json

from bimai.ft.dataset import build_examples, check_leakage, to_prompt_completion
from bimai.ft.train_lora import TrainCfg, make_trainer
from bimai.nlp.metrics import load_requests

OUT = Path("runs/ch10")
OUT.mkdir(parents=True, exist_ok=True)

ex = build_examples(n_synth=400, dev_copies=2, seed=0)
src = collections.Counter(e["source"] for e in ex)
print(f"примеров: {len(ex)}  по источникам: {dict(src)}")
print("вне темы:", sum(not e["in_scope"] for e in ex))
filled = collections.Counter(k for e in ex for k, v in e["slots"].items() if v is not None)
print("сколько раз слот заполнен:", dict(filled.most_common()))
print("утечка holdout:", check_leakage([e["text"] for e in ex], [r["text"] for r in load_requests("holdout")]))
for e in [x for x in ex if x["source"] == "synth"][:5]:
    print("  синтетика:", e["text"])
with open(OUT / "sft_examples.jsonl", "w", encoding="utf-8") as f:
    for e in ex:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")

# Токенизация так, как её делает TRL SFTTrainer: создаём тренер (обучение не запускаем)
trainer, _ = make_trainer(TrainCfg(max_steps=1))
tok = trainer.processing_class
row = trainer.train_dataset[0]
ids, labels = row["input_ids"], row["labels"]
n_loss = sum(l != -100 for l in labels)
print(f"\nпример 0: {len(ids)} токенов, из них в лоссе {n_loss} ({n_loss / len(ids):.0%})")
print("--- prompt (labels = -100, лосс не считается) ---")
print(tok.decode([i for i, l in zip(ids, labels) if l == -100]))
print("--- completion (лосс считается) ---")
print(tok.decode([i for i, l in zip(ids, labels) if l != -100]))
print("\nпервые 12 токенов ответа:")
k = next(i for i, l in enumerate(labels) if l != -100)
for i in range(k - 3, k + 12):
    print(f"  {i:4d} {tok.convert_ids_to_tokens(ids[i])!r:22} label={labels[i]}")
lens = [len(r["input_ids"]) for r in trainer.train_dataset]
print(f"\nдлина последовательностей: min={min(lens)}, медиана={sorted(lens)[len(lens) // 2]}, max={max(lens)}")
print("обучаемых параметров LoRA:", sum(p.numel() for p in trainer.model.parameters() if p.requires_grad),
      "из", sum(p.numel() for p in trainer.model.parameters()))
