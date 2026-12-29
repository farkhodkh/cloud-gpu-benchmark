# ch21/lab21_1_export.py
"""Лаб 21.1. Реранкер PyTorch → ONNX: экспорт (dynamo и TorchScript), проверка графа, динамические формы,
численная сверка с PyTorch и совпадение ранжирования на 80 эталонных вопросах (кандидаты гибрида гл. 06).
Сохраняет эталонные логиты PyTorch (runs/ch21/ref_scores.npz) и строку PyTorch eager для отчёта 21.4."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import time
import warnings

import numpy as np
import onnxruntime as ort
import torch

from bimai.trt.bench import measure, save_rows
from bimai.trt.evalrank import load_candidates, rank_metrics, score_all
from bimai.trt.export import OUTPUT, encode_pairs, export_reranker, load_reranker, torch_logits, validate_onnx

warnings.filterwarnings("ignore")
torch.set_num_threads(8)
OUT = Path("runs/ch21")
ONNX_DIR = OUT / "onnx"

# ---------------------------------------------------------------- 1. экспорт двумя экспортёрами
p_dyn = export_reranker(ONNX_DIR, dynamo=True)
p_ts = export_reranker(ONNX_DIR, dynamo=False)
for name, p in (("dynamo", p_dyn), ("torchscript", p_ts)):
    info = validate_onnx(p)
    print(f"\n[{name}] {p.name}: {info['file_mb']:.0f} МБ, opset {info['opsets']}, IR {info['ir_version']}, "
          f"узлов {info['nodes']}, параметров {info['params_m']:.1f} M")
    print(f"  входы {info['inputs']}  выходы {info['outputs']}")
    print(f"  операторы: {', '.join(f'{op}×{n}' for op, n in info['top_ops'][:8])}")

# ---------------------------------------------------------------- 2. динамические формы: одна модель — любые batch × seq
model, tok = load_reranker()
sess = ort.InferenceSession(str(p_dyn), providers=["CPUExecutionProvider"])
print("\nдинамические формы (ORT CPU):")
for b, s in ((1, 8), (7, 77), (64, 128), (2, 512)):
    feeds = {"input_ids": np.full((b, s), 5, np.int64), "attention_mask": np.ones((b, s), np.int64)}
    feeds["input_ids"][:, 0] = 0
    y = sess.run([OUTPUT], feeds)[0]
    ref = torch_logits(model, feeds)
    print(f"  batch {b:3d} × seq {s:3d} → logits {tuple(y.shape)}, max|Δ| к PyTorch {np.abs(y[:, 0] - ref).max():.2e}")

# ---------------------------------------------------------------- 3. сверка на настоящих данных: 80 вопросов × 20 кандидатов
cands = load_candidates()
print(f"\nэталон: {len(cands)} вопросов × {len(cands[0]['cands'])} кандидатов гибрида (E5 + BM25, гл. 06)")


def torch_score(q, texts):
    return torch_logits(model, encode_pairs(tok, q, texts))


def ort_score_fn(s):
    return lambda q, texts: s.run([OUTPUT], encode_pairs(tok, q, texts))[0][:, 0]


t0 = time.perf_counter()
ref = score_all(cands, torch_score)
t_torch = time.perf_counter() - t0
np.savez(OUT / "ref_scores.npz", *ref)

sess_ts = ort.InferenceSession(str(p_ts), providers=["CPUExecutionProvider"])
rows = {"гибрид без реранкера": rank_metrics(cands, None),
        "PyTorch FP32 (эталон)": rank_metrics(cands, ref, ref),
        "ONNX dynamo, ORT CPU": rank_metrics(cands, score_all(cands, ort_score_fn(sess)), ref),
        "ONNX TorchScript, ORT CPU": rank_metrics(cands, score_all(cands, ort_score_fn(sess_ts)), ref)}
print(f"\n{'вариант':28} {'MRR':>6} {'R@1':>6} {'R@5':>6} {'top1=':>6} {'τ':>6} {'max|Δ|':>9}")
for name, m in rows.items():
    print(f"{name:28} {m['mrr']:6.3f} {m['recall@1']:6.3f} {m['recall@5']:6.3f} {m.get('top1_agree', float('nan')):6.2f} "
          f"{m.get('kendall_tau', float('nan')):6.3f} {m.get('max_abs_diff', float('nan')):9.2e}")
print(f"PyTorch eager: {t_torch / len(cands) * 1000:.0f} мс на вопрос (20 пар)")

# ---------------------------------------------------------------- 4. строка отчёта: PyTorch eager, batch 20, реальная длина
q = cands[0]["question"]
texts = [x["text"] for x in cands[0]["cands"]]
feeds = encode_pairs(tok, q, texts)
row = measure(lambda: torch_logits(model, feeds), backend="pytorch-eager", model="reranker", precision="fp32",
              batch=20, seq_len=feeds["input_ids"].shape[1], iters=30,
              accuracy={k: rows["PyTorch FP32 (эталон)"][k] for k in ("mrr", "recall@1")},
              notes="torch 2.16, 8 потоков, eager attention")
save_rows([row], OUT / "results" / "pytorch_eager.json")
print(f"\nPyTorch eager, batch 20 × seq {row.seq_len}: p50 {row.p50_ms:.1f} мс, p95 {row.p95_ms:.1f} мс, "
      f"{row.throughput:.0f} пар/с")
(OUT / "lab21_1_metrics.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), "utf-8")
