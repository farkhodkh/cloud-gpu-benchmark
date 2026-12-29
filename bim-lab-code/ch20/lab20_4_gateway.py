# ch20/lab20_4_gateway.py
"""Лаб 20.4. Стек Compose: Triton + FastAPI-шлюз (/rerank, /embed) + Prometheus.
Поднимаем стек, гоняем нагрузку через шлюз, проверяем ответы, читаем метрики Triton (порт 8002) напрямую
и запросами PromQL к Prometheus, затем гасим стек (--keep — оставить работать)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import asyncio
import subprocess
import time
import warnings
from collections import Counter

import httpx
import numpy as np

from bimai.trt.bench import pct
from bimai.trt.evalrank import load_candidates
from bimai.trt.triton_repo import SERVER_DIR, model_stats, prepare_repository, scrape

warnings.filterwarnings("ignore")
COMPOSE = ["docker", "compose", "-f", str(SERVER_DIR / "compose.yaml")]
GW, PROM = "http://localhost:8090", "http://localhost:9090"

prepare_repository()
t0 = time.perf_counter()
subprocess.run(COMPOSE + ["up", "-d", "--build", "--quiet-pull"], check=True, capture_output=True)
for _ in range(180):
    try:
        if httpx.get(f"{GW}/readyz", timeout=2).status_code == 200:
            break
    except httpx.HTTPError:
        pass
    time.sleep(1)
print(f"1. compose up → шлюз ready за {time.perf_counter() - t0:.0f} с: {httpx.get(f'{GW}/readyz').json()}")
ps = subprocess.run(COMPOSE + ["ps", "--format", "{{.Service}}\t{{.Status}}"], capture_output=True, text=True).stdout
print("   " + ps.strip().replace("\n", "\n   "))

# ---------------------------------------------------------------- 2. контракт шлюза
cands = load_candidates()
c0 = cands[0]
r = httpx.post(f"{GW}/rerank", json={"query": c0["question"], "passages": [x["text"] for x in c0["cands"]],
                                     "top_k": 3}, timeout=60)
print(f"\n2. POST /rerank («{c0['question'][:45]}…», 20 пунктов, top_k=3) → {r.status_code}, "
      f"x-request-id={r.headers.get('x-request-id')}")
for it in r.json()["results"]:
    print(f"   #{it['index']:2d} {it['score']:7.3f}  {c0['cands'][it['index']]['chunk_id']}  "
          f"{'← эталон' if c0['cands'][it['index']]['chunk_id'] in c0['gold'] else ''}")
e = httpx.post(f"{GW}/embed", json={"texts": ["снеговая нагрузка Казань", "высота этажа"], "kind": "query"}).json()
print(f"   POST /embed → dim {e['dim']}, норма {np.linalg.norm(e['embeddings'][0]):.3f}, triton {e['triton_ms']} мс")
bad = httpx.post(f"{GW}/rerank", json={"query": "q", "passages": ["p"] * 65})
print(f"   65 пунктов → {bad.status_code} (валидация pydantic в шлюзе, до Triton)")

# ---------------------------------------------------------------- 3. нагрузка через шлюз
async def load(n: int = 64, conc: int = 4) -> tuple[list[float], Counter]:
    lat, codes = [], Counter()
    sem = asyncio.Semaphore(conc)
    async with httpx.AsyncClient(timeout=120) as cl:
        async def one(i: int) -> None:
            cnd = cands[i % len(cands)]
            async with sem:
                t = time.perf_counter()
                rr = await cl.post(f"{GW}/rerank", json={"query": cnd["question"],
                                                         "passages": [x["text"] for x in cnd["cands"]]})
                lat.append(time.perf_counter() - t)
                codes[rr.status_code] += 1
                await cl.post(f"{GW}/embed", json={"texts": [cnd["question"]], "kind": "query"})
        await asyncio.gather(*(one(i) for i in range(n)))
    return lat, codes


t0 = time.perf_counter()
lat, codes = asyncio.run(load())
wall = time.perf_counter() - t0
print(f"\n3. 64 запроса /rerank (+64 /embed), конкурентность 4: {dict(codes)}, p50 {pct(lat, 50) * 1000:.0f} мс, "
      f"p95 {pct(lat, 95) * 1000:.0f} мс, {len(lat) / wall:.2f} запр/с")

# ---------------------------------------------------------------- 4. метрики Triton напрямую (порт 8002)
samples = scrape("localhost:8002")
fams = sorted({n for n, _, _ in samples})
print(f"\n4. GET :8002/metrics → {len(fams)} семейств метрик, например: "
      f"{', '.join(f for f in fams if f.startswith('nv_inference'))[:300]}")
print(f"   прочие: {', '.join(f for f in fams if not f.startswith('nv_inference'))[:200]}")
for m in ("rerank", "tokenizer_rerank", "reranker_onnx", "embed_e5", "e5_onnx"):
    s = model_stats(samples, m)
    print(f"   {m:17} запросов {s['requests']:5.0f}, исполнений {s['executions']:5.0f}, ср. батч {s['avg_batch']:5.1f}, "
          f"очередь {s['avg_queue_us'] / 1000:7.2f} мс, вычисление {s['avg_compute_us'] / 1000:8.1f} мс")

# ---------------------------------------------------------------- 5. Prometheus и PromQL
time.sleep(12)                                                   # два интервала опроса (scrape_interval 5 с)
targets = httpx.get(f"{PROM}/api/v1/targets").json()["data"]["activeTargets"]
print("\n5. Prometheus targets: " + ", ".join(f"{t['labels']['job']}={t['health']}" for t in targets))
queries = {
    "запросов/с по моделям": 'sum by (model) (rate(nv_inference_request_success[1m]))',
    "ср. очередь reranker_onnx, мс":
        'sum(rate(nv_inference_queue_duration_us{model="reranker_onnx"}[1m])) / '
        'sum(rate(nv_inference_request_success{model="reranker_onnx"}[1m])) / 1000',
    "p95 шлюза /rerank, с":
        'histogram_quantile(0.95, sum by (le) (rate(gateway_request_seconds_bucket{route="/rerank"}[2m])))',
    "p95 вызова Triton из шлюза, с":
        'histogram_quantile(0.95, sum by (le, model) (rate(gateway_triton_seconds_bucket[2m])))',
}
for title, q in queries.items():
    res = httpx.get(f"{PROM}/api/v1/query", params={"query": q}).json()["data"]["result"]
    vals = ", ".join(f"{x['metric'].get('model', '')}={float(x['value'][1]):.3f}".lstrip("=") for x in res)
    print(f"   {title:32} {vals or '(нет данных)'}")

if "--keep" not in sys.argv:
    subprocess.run(COMPOSE + ["down"], check=True, capture_output=True)
    print("\ncompose down: стек остановлен и контейнеры удалены (образы оставлены)")
