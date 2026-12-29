# ch21/lab21_2_ort.py
"""Лаб 21.2. ONNX Runtime на Mac: уровни оптимизации графа, потоки, провайдеры (CPU vs CoreML),
сетка batch × seq, INT8 (динамическая и статическая QDQ с калибровкой) и её цена в качестве реранкинга.
Результаты для отчёта 21.4 — runs/ch21/results/ort_mac.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import subprocess
import time
import warnings
from collections import Counter

import numpy as np
import onnx
import torch

from bimai.trt.bench import BenchRow, measure, save_rows
from bimai.trt.evalrank import load_candidates, rank_metrics, score_all
from bimai.trt.export import OUTPUT, export_reranker
from bimai.trt.ort import OrtReranker, assigned_nodes, make_session
from bimai.trt.quant import PairCalibrationReader, calib_pairs, quantize_dynamic_int8, quantize_static_qdq

warnings.filterwarnings("ignore")
OUT = Path("runs/ch21")
ONNX_DIR = OUT / "onnx"
PY = sys.executable
fp32 = export_reranker(ONNX_DIR)                                # из лабы 21.1 (если нет — экспортирует)
rows: list[BenchRow] = []


def feeds(b: int, s: int) -> dict[str, np.ndarray]:
    ids = np.random.default_rng(0).integers(5, 250_000, (b, s), dtype=np.int64)
    ids[:, 0] = 0
    return {"input_ids": ids, "attention_mask": np.ones((b, s), np.int64)}


F = feeds(20, 128)                                              # типичный вызов: 20 кандидатов, ~128 токенов

# ---------------------------------------------------------------- A. уровни оптимизации графа
print("A. уровни оптимизации графа (ORT CPU, 8 потоков, batch 20 × seq 128)")
print(f"{'уровень':9} {'старт, с':>8} {'узлов':>6} {'p50, мс':>8}  слитые операторы")
for level in ("disable", "basic", "extended", "all"):
    opt_path = ONNX_DIR / f"reranker.fp32.opt-{level}.onnx"
    t0 = time.perf_counter()
    s = make_session(fp32, level=level, threads=8, save_optimized=opt_path)
    t_create = time.perf_counter() - t0
    g = onnx.load(str(opt_path), load_external_data=False).graph
    ops = Counter(n.op_type for n in g.node)
    fused = {k: v for k, v in ops.items() if k in ("Attention", "MultiHeadAttention", "SkipLayerNormalization",
                                                   "EmbedLayerNormalization", "BiasGelu", "FastGelu", "Gelu",
                                                   "FusedMatMul", "LayerNormalization")}
    r = measure(lambda: s.run([OUTPUT], F), backend="ort-cpu", model="reranker", precision="fp32",
                batch=20, seq_len=128)
    print(f"{level:9} {t_create:8.2f} {len(g.node):6d} {r.p50_ms:8.1f}  {fused}")
    opt_path.unlink(missing_ok=True)
    for extra in opt_path.parent.glob(opt_path.name + "*.data"):
        extra.unlink()

# ---------------------------------------------------------------- B. потоки
print("\nB. intra_op потоки (уровень all, batch 20 × seq 128)")
for th in (1, 2, 4, 8, 12):
    s = make_session(fp32, threads=th)
    r = measure(lambda: s.run([OUTPUT], F), backend="ort-cpu", model="reranker", precision="fp32",
                batch=20, seq_len=128, iters=15)
    print(f"  {th:2d} потоков: p50 {r.p50_ms:6.1f} мс, {r.throughput:5.0f} пар/с")

# ---------------------------------------------------------------- C. провайдеры: CPU vs CoreML, динамические и статические формы
print("\nC. провайдеры исполнения на Mac (batch 20 × seq 128)")
s_cpu = make_session(fp32, threads=8)
r_cpu = measure(lambda: s_cpu.run([OUTPUT], F), backend="ort-cpu", model="reranker", precision="fp32",
                batch=20, seq_len=128, notes="ORT 1.32 CPU EP, 8 потоков")
rows.append(r_cpu)
print(f"  CPU EP, динамические формы:    p50 {r_cpu.p50_ms:6.1f} мс  p95 {r_cpu.p95_ms:6.1f}")
try:
    make_session(fp32, ep="coreml")
    print("  CoreML EP, динамические формы: сессия создана")
except Exception as e:                                          # noqa: BLE001
    print(f"  CoreML EP, динамические формы: ОШИБКА — {str(e).splitlines()[0][-90:]}")
# статический «бакет»: фиксируем batch=20 и seq=128 (инструмент ORT make_dynamic_shape_fixed)
static = ONNX_DIR / "reranker.fp32.static20x128.onnx"
if not static.exists():
    tmp = ONNX_DIR / "tmp_b20.onnx"
    for src, dst, dim, val in ((fp32, tmp, "batch", 20), (tmp, static, "seq", 128)):
        subprocess.run([PY, "-m", "onnxruntime.tools.make_dynamic_shape_fixed", "--dim_param", dim,
                        "--dim_value", str(val), str(src), str(dst)], check=True)
    tmp.unlink()
ref_y = s_cpu.run([OUTPUT], F)[0]
for ep, label in (("cpu", "CPU EP, статические 20×128"), ("coreml", "CoreML EP (ALL), статические"),
                  ("coreml-ane", "CoreML EP (CPU+ANE), статич.")):
    t0 = time.perf_counter()
    s = make_session(static, ep=ep)
    t_create = time.perf_counter() - t0
    y = s.run([OUTPUT], F)[0]
    r = measure(lambda: s.run([OUTPUT], F), backend=f"ort-{ep}-static", model="reranker", precision="fp32",
                batch=20, seq_len=128, accuracy={"max_abs_diff_vs_cpu": float(np.abs(y - ref_y).max())},
                device={"cpu": "cpu", "coreml": "Core ML: ALL", "coreml-ane": "Core ML: CPU+ANE"}[ep],
                notes="фиксированные формы 20×128")
    rows.append(r)
    parts = assigned_nodes(static, ep) if ep != "cpu" else {}
    print(f"  {label:30} p50 {r.p50_ms:6.1f} мс  p95 {r.p95_ms:6.1f}  старт {t_create:4.1f} с  "
          f"max|Δ| {np.abs(y - ref_y).max():.1e}  узлы {parts}")

# ---------------------------------------------------------------- D. сетка batch × seq (ORT CPU FP32)
print("\nD. сетка batch × seq, ORT CPU FP32: p50 мс / пар в секунду")
seqs = (64, 128, 256, 512)
print("batch " + "".join(f"{f'seq {s}':>18}" for s in seqs))
for b in (1, 8, 20, 64):
    cells = []
    for s in seqs:
        f = feeds(b, s)
        r = measure(lambda: s_cpu.run([OUTPUT], f), backend="ort-cpu", model="reranker", precision="fp32",
                    batch=b, seq_len=s, iters=5 if b * s >= 64 * 256 else 12, warmup=1, notes="сетка")
        rows.append(r)
        cells.append(f"{r.p50_ms:8.1f} / {r.throughput:6.0f}")
    print(f"{b:5d} " + "".join(f"{c:>18}" for c in cells))

# ---------------------------------------------------------------- E. INT8: скорость, размер и качество ранжирования
print("\nE. INT8 против FP32: размер, скорость (20×128) и качество на 80 вопросах retrieval_qa")
cands = load_candidates()
ref_npz = np.load(OUT / "ref_scores.npz")
ref = [ref_npz[f"arr_{i}"] for i in range(len(ref_npz.files))]
tok_reader = OrtReranker(fp32).tok
t0 = time.perf_counter()
variants = {
    "fp32": fp32,
    "int8-dyn (все узлы)": quantize_dynamic_int8(fp32),
    "int8-dyn (MatMul, по каналам)": quantize_dynamic_int8(fp32, op_types=["MatMul"], per_channel=True,
                                                          suffix="int8-dynmm"),
    "int8-qdq minmax": quantize_static_qdq(fp32, PairCalibrationReader(tok_reader, calib_pairs(128)),
                                           method="minmax"),
    "int8-qdq percentile (MatMul)": quantize_static_qdq(
        fp32, PairCalibrationReader(tok_reader, calib_pairs(128), pad_to=256), method="percentile",
        op_types=["MatMul"], suffix="int8-qdq-pctmm", extra={"CalibPercentile": 99.99}),
}
print(f"(квантизация и калибровка: {time.perf_counter() - t0:.0f} с; калибровка — 128 пар из корпуса, не из эталона)")
print(f"{'вариант':30} {'МБ':>5} {'p50 мс':>7} {'MRR':>6} {'R@1':>6} {'top1=':>6} {'τ':>6} {'max|Δ|':>7}")
prec = {"fp32": "fp32", "int8-dyn (все узлы)": "int8-dyn", "int8-dyn (MatMul, по каналам)": "int8-dyn-mm",
        "int8-qdq minmax": "int8-qdq", "int8-qdq percentile (MatMul)": "int8-qdq-pct"}
for name, path in variants.items():
    rr = OrtReranker(path, ONNX_DIR, threads=8)
    m = rank_metrics(cands, score_all(cands, rr.score), ref)
    r = measure(lambda: rr.session.run([OUTPUT], F), backend="ort-cpu", model="reranker", precision=prec[name],
                batch=20, seq_len=128, accuracy=m, notes=f"{path.name}, {path.stat().st_size / 1e6:.0f} МБ")
    if name != "fp32":
        rows.append(r)
    else:
        rows[0].accuracy = m                                    # строка CPU FP32 из раздела C получает качество
    print(f"{name:30} {path.stat().st_size / 1e6:5.0f} {r.p50_ms:7.1f} {m['mrr']:6.3f} {m['recall@1']:6.3f} "
          f"{m['top1_agree']:6.2f} {m['kendall_tau']:6.3f} {m['max_abs_diff']:7.3f}")

# ---------------------------------------------------------------- F. PyTorch для сравнения: CrossEncoder гл. 06 (SDPA) и torch.compile
print("\nF. PyTorch на том же входе (batch 20 × seq 128)")
torch.set_num_threads(8)
from sentence_transformers import CrossEncoder  # noqa: E402

ce = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", device="cpu")
tf = {k: torch.from_numpy(v) for k, v in F.items()}
with torch.inference_mode():
    r = measure(lambda: ce.model(**tf), backend="pytorch-eager-sdpa", model="reranker", precision="fp32",
                batch=20, seq_len=128, notes="CrossEncoder гл. 06 (SDPA-внимание)")
rows.append(r)
print(f"  PyTorch eager (SDPA, как в bimai.rag.Reranker): p50 {r.p50_ms:6.1f} мс")
try:
    compiled = torch.compile(ce.model, dynamic=False)
    with torch.inference_mode():
        t0 = time.perf_counter()
        compiled(**tf)
        t_c = time.perf_counter() - t0
        r = measure(lambda: compiled(**tf), backend="torch-compile", model="reranker", precision="fp32",
                    batch=20, seq_len=128, notes=f"inductor, компиляция {t_c:.0f} с")
    rows.append(r)
    print(f"  torch.compile (inductor):                     p50 {r.p50_ms:6.1f} мс (компиляция {t_c:.0f} с)")
except Exception as e:                                          # noqa: BLE001
    print(f"  torch.compile не сработал: {type(e).__name__}: {str(e)[:120]}")

# ---------------------------------------------------------------- G. эмбеддер e5-small из гл. 11 — строки для отчёта
from bimai.infer.onnx_embed import export_e5, quantize_int8  # noqa: E402

e5_32 = export_e5("runs/ch11/onnx")
e5_8 = quantize_int8(e5_32)
fe = feeds(32, 128)
fe["input_ids"] = fe["input_ids"] % 250_000
for path, precision in ((e5_32, "fp32"), (e5_8, "int8-dyn")):
    s = make_session(path, threads=8)
    r = measure(lambda: s.run(None, fe), backend="ort-cpu", model="e5-small", precision=precision,
                batch=32, seq_len=128, notes=f"{path.name} (гл. 11)")
    rows.append(r)
    print(f"  e5-small ORT CPU {precision:8}: batch 32 × 128 p50 {r.p50_ms:6.1f} мс, {r.throughput:5.0f} текстов/с")

save_rows(rows, OUT / "results" / "ort_mac.json")
print(f"\nсохранено строк: {len(rows)} → {OUT / 'results' / 'ort_mac.json'}")
