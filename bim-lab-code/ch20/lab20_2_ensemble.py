# ch20/lab20_2_ensemble.py
"""Лаб 20.2. Python backend, ансамбли и версии моделей.
1) токенизатор Python backend БЕЗ Triton (подмена pb_utils) — совпадает ли с HF-токенизатором;
2) ансамбль rerank на 80 эталонных вопросах: MRR и совпадение с ORT/PyTorch (качество не должно измениться);
3) ансамбль embed_e5: косинус с эмбеддером гл. 11;
4) версии: кладём версию 2 (INT8) рядом с 1, перезагружаем модель через API репозитория (explicit mode),
   смотрим, какая версия обслуживается по version_policy, и откатываемся.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import time
import warnings

import numpy as np
import tritonclient.http as th

from bimai.trt.evalrank import load_candidates, rank_metrics, score_all
from bimai.trt.export import encode_pairs
from bimai.trt.pb_mock import load_python_model, run_python_model
from bimai.trt.quant import quantize_dynamic_int8
from bimai.trt.triton_repo import (REPO, embed_http, prepare_repository, rerank_http, start_triton, stop_triton,
                                   wait_ready)

warnings.filterwarnings("ignore")
URL = "localhost:8000"
placed = prepare_repository()

# ---------------------------------------------------------------- 1. Python backend без сервера
from transformers import AutoTokenizer  # noqa: E402

hf = AutoTokenizer.from_pretrained(str(REPO / "tokenizer_rerank" / "1"))
tm = load_python_model(REPO / "tokenizer_rerank")
cands = load_candidates()
same, total = 0, 0
for c in cands[:40]:
    texts = [x["text"] for x in c["cands"]]
    out = run_python_model(tm, {"QUERY": [c["question"]] * len(texts), "DOC": texts})[0]
    ref = encode_pairs(hf, c["question"], texts)
    same += int(out["input_ids"].shape == ref["input_ids"].shape and (out["input_ids"] == ref["input_ids"]).all())
    total += 1
print(f"1. tokenizer_rerank/1/model.py без Triton: совпадение с HF-токенизатором {same}/{total} запросов "
      f"(формы и id)")
two = run_python_model(tm, {"QUERY": ["снег"], "DOC": ["короткий пункт"]},
                       {"QUERY": ["снег"] * 2, "DOC": ["пункт", "длинный пункт " * 30]})
print(f"   два запроса в одном execute(): формы {[o['input_ids'].shape for o in two]} — у каждого своя длина")

# ---------------------------------------------------------------- 2. ансамбль на эталоне
start_triton(args=["--model-control-mode=explicit", "--load-model=*", "--strict-readiness=true"])
print(f"\n2. Triton (explicit model control) ready за {wait_ready(URL):.1f} с")
ref_npz = np.load("runs/ch21/ref_scores.npz")
ref = [ref_npz[f"arr_{i}"] for i in range(len(ref_npz.files))]
t0 = time.perf_counter()
tri = score_all(cands, lambda q, t: rerank_http(URL, q, t))
dt = (time.perf_counter() - t0) / len(cands)
m = rank_metrics(cands, tri, ref)
print(f"   ансамбль rerank, 80 вопросов × 20 пунктов: MRR {m['mrr']:.3f}, R@1 {m['recall@1']:.3f}, "
      f"top-1 = эталону {m['top1_agree']:.2f}, τ {m['kendall_tau']:.3f}, max|Δ| {m['max_abs_diff']:.1e}; "
      f"{dt * 1000:.0f} мс/вопрос (последовательно)")

c = th.InferenceServerClient(URL)
for name in ("rerank", "tokenizer_rerank", "reranker_onnx"):    # статистика: GET /v2/models/<m>/stats
    st = c.get_inference_statistics(name)["model_stats"][0]
    inf, n = st["inference_stats"], max(st["inference_stats"]["success"]["count"], 1)
    print(f"   {name:17} запросов {inf['success']['count']:4d}, исполнений {st['execution_count']:4d}, "
          f"среднее: очередь {inf['queue']['ns'] / n / 1e6:6.2f} мс, вычисление {inf['compute_infer']['ns'] / n / 1e6:7.1f} мс")

# ---------------------------------------------------------------- 3. эмбеддер
from bimai.infer.onnx_embed import OnnxE5Embedder  # noqa: E402

texts = ["снеговая нагрузка в Казани", "минимальная высота этажа жилого дома", "расчётное сопротивление суглинка"]
e_tri = embed_http(URL, texts, "query")
for name, path in (("e5 FP32 (тот же файл)", Path(placed["e5_onnx/1/model.onnx"])),
                   ("e5 INT8 (гл. 11)", Path("runs/ch11/onnx/e5-small.int8.onnx"))):
    e_loc = OnnxE5Embedder(path).encode(texts, "query")
    print(f"3. embed_e5 против локального {name:22}: косинус min {(e_tri * e_loc).sum(1).min():.4f}")

# ---------------------------------------------------------------- 4. версии модели
v2_dir = REPO / "reranker_onnx" / "2"
v2_dir.mkdir(exist_ok=True)
src = quantize_dynamic_int8(Path("runs/ch21/onnx/reranker.fp32.onnx"), op_types=["MatMul"], per_channel=True,
                            suffix="int8-dynmm")
(v2_dir / "model.onnx").unlink(missing_ok=True)
(v2_dir / "model.onnx").hardlink_to(src)
print(f"\n4. добавили версию 2 ({src.name}); до перезагрузки: "
      f"v1 ready={c.is_model_ready('reranker_onnx', '1')}, v2 ready={c.is_model_ready('reranker_onnx', '2')}")
t0 = time.perf_counter()
c.load_model("reranker_onnx")                                   # POST /v2/repository/models/reranker_onnx/load
print(f"   load_model за {time.perf_counter() - t0:.1f} с → v1 ready={c.is_model_ready('reranker_onnx', '1')}, "
      f"v2 ready={c.is_model_ready('reranker_onnx', '2')}  (version_policy latest: 1)")
q0, t0_ = cands[0]["question"], [x["text"] for x in cands[0]["cands"]]
s_v2 = rerank_http(URL, q0, t0_)
print(f"   ансамбль (model_version: -1) теперь идёт в v2: max|Δ| к v1 = {np.abs(s_v2 - tri[0]).max():.3f}")
cfg = json.loads(json.dumps(c.get_model_config("reranker_onnx")))
cfg["version_policy"] = {"specific": {"versions": [1, 2]}}       # обслуживать обе версии одновременно
c.load_model("reranker_onnx", config=json.dumps(cfg))            # переопределение конфига при загрузке
print(f"   version_policy specific [1, 2]: v1 ready={c.is_model_ready('reranker_onnx', '1')}, "
      f"v2 ready={c.is_model_ready('reranker_onnx', '2')} — A/B или канареечный выпуск по номеру версии")
(v2_dir / "model.onnx").unlink()
v2_dir.rmdir()
c.load_model("reranker_onnx")                                    # откат: конфиг с диска, версия 2 удалена
print(f"   откат: версия 2 удалена с диска, load_model → v1 ready={c.is_model_ready('reranker_onnx', '1')}")

# ---------------------------------------------------------------- 5. ограничения контракта
try:
    rerank_http(URL, "вопрос", ["пункт"] * 65)
except Exception as e:                                           # noqa: BLE001
    print(f"\n5. 65 пунктов при max_batch_size 64 → {str(e)[:110]}")
c.close()
stop_triton()
print("контейнер удалён")
