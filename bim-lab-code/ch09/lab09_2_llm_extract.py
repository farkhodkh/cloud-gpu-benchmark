# ch09/lab09_2_llm_extract.py
"""Лаб 09.2. Извлечение слотов локальной LLM (Qwen3-0.6B, CPU/MPS): zero-shot vs few-shot.
Режим выбираем по dev, итоговое качество сообщаем по holdout."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import statistics

from bimai.infer.hf_local import HFLocalLLM
from bimai.nlp.llm_extract import extract_llm
from bimai.nlp.metrics import format_report, load_requests, score

OUT = Path("runs/ch09")
OUT.mkdir(parents=True, exist_ok=True)

llm = HFLocalLLM()                       # Qwen/Qwen3-0.6B, fp32; устройство: cuda → mps → cpu
print(f"модель {llm.model}, устройство {llm.device}, {llm.dtype}")

summary = {}
for split in ("dev", "holdout"):
    rows = load_requests(split)
    for few_shot in (False, True):
        name = "few-shot" if few_shot else "zero-shot"
        res = [extract_llm(r["text"], llm, few_shot=few_shot) for r in rows]
        rep = score(rows, [x.slots for x in res], [x.in_scope for x in res])
        lat = [x.latency_s for x in res]
        valid = sum(x.valid_json for x in res) / len(res)
        summary[(split, name)] = (rep, valid, lat)
        with open(OUT / f"llm_{name}_{split}.jsonl", "w", encoding="utf-8") as f:
            for r, x in zip(rows, res):
                f.write(json.dumps({"id": r["id"], "raw": x.raw, "slots": x.slots, "in_scope": x.in_scope,
                                    "latency_s": round(x.latency_s, 3)}, ensure_ascii=False) + "\n")
        (OUT / f"llm_{name}_{split}.json").write_text(json.dumps(
            {**rep.summary(), "valid_json": valid, "p50_s": statistics.median(lat)}, indent=1))

print(f"\n{'выборка':8} {'режим':10} {'P':>6} {'R':>6} {'F1':>6} {'EM':>6} {'scope':>6} {'JSON':>5} {'p50, с':>7}")
for (split, name), (rep, valid, lat) in summary.items():
    s = rep.summary()
    print(f"{split:8} {name:10} {s['P']:6.3f} {s['R']:6.3f} {s['F1']:6.3f} {s['EM']:6.3f} "
          f"{s['scope_acc']:6.3f} {valid:5.0%} {statistics.median(lat):7.2f}")

rep, _, _ = summary[("holdout", "zero-shot")]
print("\n" + format_report(rep, "LLM zero-shot, holdout"))
print("ошибки (id, слот, предсказано, эталон):")
for e in rep.errors:
    print("  ", e)
rep, _, _ = summary[("holdout", "few-shot")]
copied = [e for e in rep.errors if e[0] in ("h05", "h03")]
print("\nfew-shot, примеры ошибок h03/h05:", copied)
