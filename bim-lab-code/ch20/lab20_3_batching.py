# ch20/lab20_3_batching.py
"""Лаб 20.3. Динамический батчинг и экземпляры моделей в Triton (CPU на Mac; на GPU — тот же скрипт, --gpu).
S1. Мелкие запросы (1 пара × 128 токенов) прямо в reranker_onnx при конкурентности 1/8/32:
    без батчинга против dynamic_batching — средний размер батча из статистики сервера, задержка, пропускная.
S2. Настоящие запросы RAG (20 пар из эталона) в ансамбль rerank при конкурентности 1/4/8:
    1 экземпляр × 8 потоков против 2 × 4; паддинг «до длинной пары запроса» против фиксированных 256 токенов.
Конфигурации меняются БЕЗ правки файлов: load_model(config=…) в режиме explicit (API репозитория).
Результат: runs/ch20/batching.json (+ строки Benchmark Report в runs/ch21/results/triton_mac.json)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import asyncio
import copy
import json
import time
import warnings

import numpy as np
import tritonclient.http as th

from bimai.trt.bench import BenchRow, save_rows
from bimai.trt.evalrank import load_candidates
from bimai.trt.triton_repo import bytes_input, load_test, prepare_repository, start_triton, stop_triton, wait_ready

warnings.filterwarnings("ignore")
GPU = "--gpu" in sys.argv
URL = "localhost:8000"
N1, N2 = 96, 24                                   # запросов на уровень конкурентности в S1 и S2
OUT = Path("runs/ch20")
OUT.mkdir(parents=True, exist_ok=True)

if not GPU:
    prepare_repository()
    start_triton(args=["--model-control-mode=explicit", "--load-model=*", "--strict-readiness=true"])
print(f"Triton ready за {wait_ready(URL):.1f} с")
c = th.InferenceServerClient(URL)
base_rr = c.get_model_config("reranker_onnx")
base_tok = c.get_model_config("tokenizer_rerank")


def reload(name: str, base: dict, **changes) -> None:
    cfg = copy.deepcopy(base)
    for k, v in changes.items():
        if v is None:
            cfg.pop(k, None)
        else:
            cfg[k] = v
    c.load_model(name, config=json.dumps(cfg))


def counters(name: str) -> tuple[int, int]:
    st = c.get_inference_statistics(name)["model_stats"][0]
    return int(st["inference_count"]), int(st["execution_count"])


def run(model: str, make, conc: int, n: int, output: str, stat_model: str) -> dict:
    i0, e0 = counters(stat_model)
    r = asyncio.run(load_test(URL, model, make, concurrency=conc, n_requests=n, output=output))
    i1, e1 = counters(stat_model)
    r["avg_batch"] = (i1 - i0) / max(e1 - e0, 1)
    return r


results: dict[str, list] = {"S1": [], "S2": []}
threads = lambda n: {"intra_op_thread_count": {"string_value": str(n)},     # noqa: E731
                     "inter_op_thread_count": {"string_value": "1"}}
kind = "KIND_GPU" if GPU else "KIND_CPU"

# ---------------------------------------------------------------- S1: мелкие запросы, батчинг
ids = np.full((1, 128), 5, dtype=np.int64)
ids[0, 0] = 0
mask = np.ones((1, 128), dtype=np.int64)


def make_pair(mod, i):
    a, b = mod.InferInput("input_ids", [1, 128], "INT64"), mod.InferInput("attention_mask", [1, 128], "INT64")
    a.set_data_from_numpy(ids)
    b.set_data_from_numpy(mask)
    return [a, b]


print("\nS1. 1 пара × 128 токенов на запрос → reranker_onnx (1 экземпляр × 8 потоков)")
print(f"{'конфигурация':34} {'conc':>4} {'p50 мс':>8} {'p95 мс':>8} {'запр/с':>7} {'ср. батч':>8}")
s1_cfgs = {
    "без батчинга": {"dynamic_batching": None},
    "dynamic_batching, delay 2 мс": {"dynamic_batching": {"max_queue_delay_microseconds": 2000}},
    "dynamic_batching, preferred 16/32": {"dynamic_batching": {"preferred_batch_size": [16, 32],
                                                                "max_queue_delay_microseconds": 5000}},
}
for name, ch in s1_cfgs.items():
    reload("reranker_onnx", base_rr, instance_group=[{"count": 1, "kind": kind}], parameters=threads(8),
           model_warmup=None, **ch)
    for conc in (1, 8, 32):
        r = run("reranker_onnx", make_pair, conc, N1, "logits", "reranker_onnx")
        results["S1"].append({"config": name, **r})
        print(f"{name:34} {conc:4d} {r['p50_ms']:8.1f} {r['p95_ms']:8.1f} {r['rps']:7.1f} {r['avg_batch']:8.1f}")

# ---------------------------------------------------------------- S2: настоящие запросы RAG через ансамбль
cands = load_candidates()


def make_rag(mod, i):
    cnd = cands[i % len(cands)]
    texts = [x["text"] for x in cnd["cands"]]
    return [bytes_input(mod, "QUERY", [cnd["question"]] * len(texts)), bytes_input(mod, "DOC", texts)]


print("\nS2. запрос RAG = 20 пар (эталон) → ансамбль rerank")
print(f"{'конфигурация':40} {'conc':>4} {'p50 мс':>8} {'p95 мс':>8} {'запр/с':>7} {'пар/с':>6} {'ср. батч':>8}")
s2_cfgs = [
    ("1 экз. × 8 потоков, паддинг longest", 1, 8, "0"),
    ("2 экз. × 4 потока, паддинг longest", 2, 4, "0"),
    ("2 экз. × 4 потока, паддинг 256", 2, 4, "256"),
]
dyn = {"preferred_batch_size": [40, 60], "max_queue_delay_microseconds": 2000}
rows = []
for name, inst, th_n, pad in s2_cfgs:
    tok_params = copy.deepcopy(base_tok["parameters"])
    tok_params["PAD_TO"] = {"string_value": pad}
    tok_params["MAX_LEN"] = {"string_value": "256" if pad != "0" else "512"}
    reload("tokenizer_rerank", base_tok, parameters=tok_params)
    reload("reranker_onnx", base_rr, instance_group=[{"count": inst, "kind": kind}], parameters=threads(th_n),
           dynamic_batching=dyn)
    for conc in (1, 4, 8):
        r = run("rerank", make_rag, conc, N2, "SCORE", "reranker_onnx")
        r["pairs_per_s"] = r["rps"] * 20
        results["S2"].append({"config": name, **r})
        print(f"{name:40} {conc:4d} {r['p50_ms']:8.0f} {r['p95_ms']:8.0f} {r['rps']:7.2f} {r['pairs_per_s']:6.0f} "
              f"{r['avg_batch']:8.1f}")
        rows.append(BenchRow(backend="triton-ort-cpu" if not GPU else "triton-gpu", model="reranker",
                             precision="fp32", batch=20, seq_len=0 if pad == "0" else 256, p50_ms=r["p50_ms"],
                             p95_ms=r["p95_ms"], mean_ms=float("nan"), throughput=r["pairs_per_s"],
                             device="docker-cpu" if not GPU else "gpu",
                             notes=f"ансамбль rerank, {name}, concurrency {conc}, реальные запросы"))

(OUT / "batching.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), "utf-8")
save_rows(rows, Path("runs/ch21/results") / ("triton_gpu.json" if GPU else "triton_mac.json"))
c.close()
if not GPU:
    stop_triton()
print("\nсохранено: runs/ch20/batching.json; контейнер удалён")
