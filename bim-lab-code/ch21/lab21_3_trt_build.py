# ch21/lab21_3_trt_build.py
"""Лаб 21.3. TensorRT 11 на облачном GPU NVIDIA: engine FP32 / FP16 / INT8 (Q/DQ) / FP8 для реранкера,
профиль форм, timing cache, исполнение через execution context, точность на эталоне и бенчмарк.
НЕ ЗАПУСКАЛСЯ в курсе: нужен GPU NVIDIA. Запуск — в контейнере nvcr.io/nvidia/tensorrt:26.11-py3:

    python ch21/lab21_3_trt_build.py                    # все доступные ONNX-варианты из runs/ch21/onnx
    python ch21/lab21_3_trt_build.py --ort              # + ORT CUDA EP / TensorRT EP (если есть onnxruntime-gpu)
Результат: runs/ch21/trt/*.plan, runs/ch21/results/gpu_<gpu>.json (строки Benchmark Report).
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from bimai.trt.bench import measure, save_rows
from bimai.trt.engine import RERANK_PROFILE, TrtRunner, build_engine, trt_version
from bimai.trt.evalrank import load_candidates, rank_metrics, score_all
from bimai.trt.export import encode_pairs

ap = argparse.ArgumentParser()
ap.add_argument("--ort", action="store_true", help="также ORT CUDA EP и TensorRT EP")
ap.add_argument("--opt-level", type=int, default=3)
a = ap.parse_args()

ONNX_DIR, TRT_DIR, OUT = Path("runs/ch21/onnx"), Path("runs/ch21/trt"), Path("runs/ch21/results")

# ---------------------------------------------------------------- 0. проверка окружения
q = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total",
                    "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
gpu, cc, driver, mem = [x.strip() for x in q.split(",")]
cc_f = float(cc)
print(f"GPU {gpu}, compute capability {cc}, драйвер {driver}, VRAM {mem}; TensorRT {trt_version()}")
if cc_f < 7.5:
    sys.exit("TensorRT 11.5 требует compute capability ≥ 7.5")

# ---------------------------------------------------------------- 1. варианты модели → engine
variants = {  # точность → ONNX (FP16/INT8/FP8 готовит lab21_3a_modelopt.py; INT8 ORT-QDQ — из лабы 21.2)
    "fp32": ONNX_DIR / "reranker.fp32.onnx",
    "fp16": ONNX_DIR / "reranker.fp16.mo.onnx",
    "int8-qdq": ONNX_DIR / "reranker.int8.mo.onnx",
    "int8-qdq-ort": ONNX_DIR / "reranker.int8-qdq-pctmm.onnx",
    "fp8": ONNX_DIR / "reranker.fp8.mo.onnx",
}
if cc_f < 8.9:                                       # FP8 — Ada (8.9), Hopper (9.0), Blackwell (10.x/12.x)
    variants.pop("fp8")
cache = TRT_DIR / f"timing-{gpu.replace(' ', '_')}.cache"
engines = {}
for prec, onnx_path in variants.items():
    if not onnx_path.exists():
        print(f"  {prec}: нет {onnx_path.name} — пропуск")
        continue
    plan = TRT_DIR / f"reranker.{prec}.plan"
    info = build_engine(onnx_path, plan, profile=RERANK_PROFILE, timing_cache=cache, opt_level=a.opt_level)
    engines[prec] = plan
    print(f"  {prec:13} сборка {info['build_s']:6.1f} с, engine {info['size_mb']:5.0f} МБ")
# повторная сборка FP16 с тёплым timing cache — сколько экономит кэш
if "fp16" in engines:
    info2 = build_engine(variants["fp16"], TRT_DIR / "reranker.fp16.rebuild.plan", timing_cache=cache)
    print(f"  fp16 повторно с timing cache: {info2['build_s']:.1f} с")

# ---------------------------------------------------------------- 2. точность на 80 вопросах + задержка
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(str(ONNX_DIR))
cands = load_candidates()
ref_npz = np.load("runs/ch21/ref_scores.npz")                    # эталон PyTorch FP32 с Mac (лаба 21.1)
ref = [ref_npz[f"arr_{i}"] for i in range(len(ref_npz.files))]
rng = np.random.default_rng(0)
rows = []
for prec, plan in engines.items():
    run = TrtRunner(plan)
    m = rank_metrics(cands, score_all(cands, lambda qq, tt: run(encode_pairs(tok, qq, tt))[:, 0]), ref)
    for b, s in ((1, 128), (20, 128), (20, 256), (64, 128), (64, 512)):
        ids = rng.integers(5, 250_000, (b, s), dtype=np.int64)
        ids[:, 0] = 0
        feeds = {"input_ids": ids, "attention_mask": np.ones((b, s), np.int64)}
        r = measure(lambda: run(feeds), backend="trt", model="reranker", precision=prec, batch=b, seq_len=s,
                    device=gpu, iters=100, mem_mb=run.device_memory_mb, accuracy=m if (b, s) == (20, 128) else {},
                    notes=f"TensorRT {trt_version()}, H2D+D2H включены")
        r.mem_source = "trt activations"
        rows.append(r)
    print(f"  {prec:13} MRR {m['mrr']:.3f} top1= {m['top1_agree']:.2f} τ {m['kendall_tau']:.3f} | "
          f"20×128 p50 {rows[-4].p50_ms:.2f} мс | слоёв после слияний {len(run.layer_info())}")
    run.close()

# ---------------------------------------------------------------- 3. (опц.) ONNX Runtime на GPU: CUDA EP и TensorRT EP
if a.ort:
    try:
        from bimai.trt.ort import OrtReranker

        for ep, prec, kw in (("cuda", "fp32", {}), ("trt", "fp16", {"fp16": True, "profile": {
                "input_ids": ("1x8", "20x128", "64x512"), "attention_mask": ("1x8", "20x128", "64x512")}})):
            rr = OrtReranker(variants["fp32"], ONNX_DIR, ep=ep, **kw)
            m = rank_metrics(cands, score_all(cands, rr.score), ref)
            feeds = encode_pairs(tok, cands[0]["question"], [x["text"] for x in cands[0]["cands"]],
                                 padding="max_length", pad_to=128)
            r = measure(lambda: rr.session.run(None, feeds), backend=f"ort-{ep}", model="reranker",
                        precision=prec, batch=20, seq_len=128, device=gpu, iters=100, accuracy=m)
            rows.append(r)
            print(f"  ORT {ep}: p50 {r.p50_ms:.2f} мс, MRR {m['mrr']:.3f}")
    except Exception as e:                                       # noqa: BLE001
        print(f"  ORT GPU пропущен: {type(e).__name__}: {e}")

path = save_rows(rows, OUT / f"gpu_{gpu.replace(' ', '_')}.json")
print(f"→ {path}; отчёт: python -m bimai.trt.report runs/ch21/results")
(TRT_DIR / "env.json").write_text(json.dumps({"gpu": gpu, "cc": cc, "driver": driver, "trt": trt_version(),
                                              "at": time.strftime("%F %T")}), "utf-8")
