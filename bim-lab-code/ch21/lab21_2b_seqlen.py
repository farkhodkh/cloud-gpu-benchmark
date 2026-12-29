# ch21/lab21_2b_seqlen.py
"""Лаб 21.2, дополнение. Длина последовательности — главный рычаг скорости реранкера.
Сколько токенов реально у запросов RAG после паддинга «до самой длинной пары», и что даёт обрезка пунктов
до 256 / 128 токенов: скорость против качества (MRR, согласие с эталоном) на 80 вопросах."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import time
import warnings

import numpy as np

from bimai.trt.evalrank import load_candidates, rank_metrics, score_all
from bimai.trt.export import encode_pairs
from bimai.trt.ort import OrtReranker

warnings.filterwarnings("ignore")
cands = load_candidates()
d = np.load("runs/ch21/ref_scores.npz")
ref = [d[f"arr_{i}"] for i in range(len(d.files))]
rr = OrtReranker("runs/ch21/onnx/reranker.fp32.onnx", threads=8)
L = [encode_pairs(rr.tok, c["question"], [x["text"] for x in c["cands"]])["input_ids"].shape[1] for c in cands]
print(f"длина батча (паддинг до самой длинной из 20 пар): p50 {np.percentile(L, 50):.0f}, "
      f"p90 {np.percentile(L, 90):.0f}, max {max(L)}; у {np.mean(np.array(L) == 512):.0%} вопросов упирается в 512")
out = {}
print(f"{'max_length':>10} {'MRR':>6} {'R@1':>6} {'top1=':>6} {'τ':>6} {'мс/вопрос':>10}")
for ml in (512, 256, 128):
    rr.max_length = ml
    t0 = time.perf_counter()
    m = rank_metrics(cands, score_all(cands, rr.score), ref)
    ms = (time.perf_counter() - t0) / len(cands) * 1000
    out[ml] = {**m, "ms_per_query": ms}
    print(f"{ml:10d} {m['mrr']:6.3f} {m['recall@1']:6.3f} {m['top1_agree']:6.2f} {m['kendall_tau']:6.3f} {ms:10.0f}")
Path("runs/ch21/seqlen.json").write_text(json.dumps(out, indent=1), "utf-8")
