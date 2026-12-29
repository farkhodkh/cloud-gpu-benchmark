# ch11/lab11_3_onnx_embedder.py
"""Лаб 11.3. multilingual-e5-small: PyTorch vs ONNX Runtime FP32 vs ONNX Runtime INT8 на CPU.
Скорость, размер, косинус между векторами и совпадение top-3 поиска по пунктам норм."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time
import warnings

import numpy as np
import torch

from bimai.infer.onnx_embed import OnnxE5Embedder, TorchE5Embedder, export_e5, quantize_int8

warnings.filterwarnings("ignore")
OUT = Path("runs/ch11/onnx")
torch.set_num_threads(8)

try:                                              # корпус норм (гл. 03); если его ещё нет — маленький набор
    from bimai.corpus import load_clauses
    passages = [f"{c.doc_id} п. {c.clause_id}. {c.text}" for c in load_clauses()]
except Exception:                                 # noqa: BLE001
    passages = []
if len(passages) < 20:
    passages = [
        "Вес снегового покрова Sg для снегового района IV принимается 2.0 кПа.",
        "Нормативное значение ветрового давления w0 для района II — 0.30 кПа.",
        "Высота этажа жилого здания от пола до пола принимается не менее 2.8 м.",
        "При отметке пола верхнего этажа более 28 м предусматривают не менее двух лифтов.",
        "Расчётное сопротивление суглинка R0 для фундаментов шириной 1 м на глубине 2 м — 220 кПа.",
        "Толщина монолитной плиты перекрытия жилого здания — не менее 0.16 м и не менее L/30.",
        "Защитный слой бетона для фундаментов с бетонной подготовкой — 40 мм.",
        "Ширина эвакуационного выхода — не менее 0.8 м, при числе эвакуирующихся более 50 — 1.2 м.",
        "Требуемое сопротивление теплопередаче наружных стен для Казани — 3.35 м²·°С/Вт.",
        "Полезная нагрузка на перекрытия квартир — 1.5 кПа, коэффициент надёжности 1.3.",
    ] * 3
queries = ["снеговая нагрузка в Казани", "какая минимальная высота этажа в жилом доме",
           "сколько нужно лифтов в 12-этажном доме", "расчётное сопротивление грунта суглинок",
           "толщина плиты перекрытия", "ширина эвакуационного выхода", "сопротивление теплопередаче стены",
           "нагрузка на перекрытие квартиры"]
print(f"пассажей {len(passages)}, запросов {len(queries)}")

t0 = time.perf_counter()
p32 = export_e5(OUT)
p8 = quantize_int8(p32)                                                   # все узлы, в т.ч. таблица эмбеддингов
p8m = quantize_int8(p32, per_channel=True, op_types=["MatMul"], suffix="int8mm")  # только MatMul, по каналам
print(f"экспорт + квантизация: {time.perf_counter() - t0:.1f} с; fp32 {p32.stat().st_size / 1e6:.0f} МБ, "
      f"int8 {p8.stat().st_size / 1e6:.0f} МБ, int8 MatMul {p8m.stat().st_size / 1e6:.0f} МБ")

models = {"torch fp32": TorchE5Embedder(), "onnx fp32": OnnxE5Embedder(p32), "onnx int8": OnnxE5Embedder(p8),
          "onnx int8mm": OnnxE5Embedder(p8m)}
batch = passages[:32]
vecs, qvecs = {}, {}
print(f"\n{'вариант':11} {'1 запрос, мс':>13} {'батч 32, мс':>12} {'пассажей/с':>11}")
for name, m in models.items():
    m.encode(["прогрев"], "query"); m.encode(batch, "passage")
    t1 = []
    for q in queries * 3:
        t0 = time.perf_counter(); m.encode([q], "query"); t1.append(time.perf_counter() - t0)
    tb = []
    for _ in range(5):
        t0 = time.perf_counter(); m.encode(batch, "passage"); tb.append(time.perf_counter() - t0)
    vecs[name] = m.encode(passages, "passage")
    qvecs[name] = m.encode(queries, "query")
    print(f"{name:11} {np.median(t1) * 1000:13.1f} {np.median(tb) * 1000:12.0f} {32 / np.median(tb):11.0f}")

ref_p, ref_q = vecs["torch fp32"], qvecs["torch fp32"]
top_ref = np.argsort(-(ref_q @ ref_p.T), axis=1)[:, :3]
print(f"\n{'вариант':11} {'cos min':>8} {'cos mean':>9} {'top-1 =':>8} {'top-3 ∩':>8}")
for name in ("onnx fp32", "onnx int8", "onnx int8mm"):
    cos = np.concatenate([(vecs[name] * ref_p).sum(1), (qvecs[name] * ref_q).sum(1)])
    top = np.argsort(-(qvecs[name] @ vecs[name].T), axis=1)[:, :3]
    top1 = np.mean(top[:, 0] == top_ref[:, 0])
    overlap = np.mean([len(set(a) & set(b)) / 3 for a, b in zip(top, top_ref)])
    print(f"{name:11} {cos.min():8.4f} {cos.mean():9.4f} {top1:8.2f} {overlap:8.2f}")
print("\nпример: запрос →", queries[0], "→", passages[top_ref[0, 0]][:90])
