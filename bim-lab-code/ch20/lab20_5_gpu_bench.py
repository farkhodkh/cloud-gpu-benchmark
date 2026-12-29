# ch20/lab20_5_gpu_bench.py
"""Лаб 20.5. Triton на облачном GPU: rerank (ORT CPU) vs reranker_onnx_trt (ORT + TensorRT EP) vs rerank_trt
(TensorRT engine) при конкурентности 1/4/16/64 и утилизация GPU (nvidia-smi, опрос раз в 0.5 с).
НЕ ЗАПУСКАЛСЯ в курсе: нужен GPU NVIDIA. Запускается ch20/cloud/run_triton_gpu.sh после подъёма стека."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import asyncio
import subprocess
import threading
import time

import numpy as np

from bimai.trt.bench import BenchRow, save_rows
from bimai.trt.evalrank import load_candidates
from bimai.trt.triton_repo import bytes_input, load_test

URL = "localhost:8000"
cands = load_candidates()
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                     text=True, check=True).stdout.strip().splitlines()[0]


class GpuSampler(threading.Thread):
    """Фоновый опрос nvidia-smi: утилизация SM (%) и занятая память (МБ)."""

    def __init__(self, period: float = 0.5):
        super().__init__(daemon=True)
        self.period, self.samples, self.stop_flag = period, [], False

    def run(self) -> None:
        while not self.stop_flag:
            out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
            u, m = out.strip().splitlines()[0].split(",")
            self.samples.append((float(u), float(m)))
            time.sleep(self.period)


def make_rag(mod, i):
    c = cands[i % len(cands)]
    texts = [x["text"] for x in c["cands"]]
    return [bytes_input(mod, "QUERY", [c["question"]] * len(texts)), bytes_input(mod, "DOC", texts)]


def make_tokens(mod, i):                       # reranker_onnx_trt — без токенизатора: фиксированные 20×128
    ids = np.full((20, 128), 5, np.int64)
    ids[:, 0] = 0
    a, b = mod.InferInput("input_ids", [20, 128], "INT64"), mod.InferInput("attention_mask", [20, 128], "INT64")
    a.set_data_from_numpy(ids)
    b.set_data_from_numpy(np.ones_like(ids))
    return [a, b]


rows = []
print(f"GPU: {gpu}")
print(f"{'модель':18} {'conc':>4} {'p50 мс':>8} {'p95 мс':>8} {'запр/с':>7} {'пар/с':>7} {'GPU %':>6} {'VRAM МБ':>8}")
for model, make, out, prec in (("rerank", make_rag, "SCORE", "fp32"),
                               ("reranker_onnx_trt", make_tokens, "logits", "fp16"),
                               ("rerank_trt", make_rag, "SCORE", "fp16")):
    for conc in (1, 4, 16, 64):
        s = GpuSampler()
        s.start()
        r = asyncio.run(load_test(URL, model, make, concurrency=conc, n_requests=max(64, conc * 8),
                                  output=out, protocol="grpc"))
        s.stop_flag = True
        s.join()
        util = np.mean([u for u, _ in s.samples]) if s.samples else float("nan")
        vram = max((m for _, m in s.samples), default=float("nan"))
        print(f"{model:18} {conc:4d} {r['p50_ms']:8.1f} {r['p95_ms']:8.1f} {r['rps']:7.1f} {r['rps'] * 20:7.0f} "
              f"{util:6.0f} {vram:8.0f}")
        rows.append(BenchRow(backend=f"triton-{model}", model="reranker", precision=prec, batch=20, seq_len=128,
                             p50_ms=r["p50_ms"], p95_ms=r["p95_ms"], mean_ms=float("nan"), throughput=r["rps"] * 20,
                             mem_mb=vram, mem_source="nvidia-smi", device=gpu,
                             accuracy={"gpu_util_pct": float(util)}, notes=f"concurrency {conc}, gRPC"))
save_rows(rows, Path("runs/ch21/results") / f"triton_gpu_{gpu.replace(' ', '_')}.json")
