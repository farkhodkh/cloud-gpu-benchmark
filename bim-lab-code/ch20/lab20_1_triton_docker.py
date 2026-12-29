# ch20/lab20_1_triton_docker.py
"""Лаб 20.1. Triton в Docker на Mac (arm64, без GPU): образ, репозиторий, запуск, протокол KServe v2.
Шаги: архитектуры образа → подготовка и офлайн-проверка репозитория → docker run → health/metadata/config →
«сырой» HTTP-запрос с тензорами в JSON → тот же сервер через gRPC-клиент. Контейнер удаляется в конце
(флаг --keep оставляет его для лабы 20.2)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import subprocess
import time

import httpx
import numpy as np

from bimai.trt.triton_repo import (BASE_IMAGE, IMAGE, REPO, check_repository, image_architectures, logs,
                                   prepare_repository, start_triton, stop_triton, wait_ready)

KEEP = "--keep" in sys.argv
URL = "localhost:8000"

# ---------------------------------------------------------------- 1. образ: для каких платформ он есть
print(f"1. {BASE_IMAGE}: платформы в манифесте → {image_architectures()}")
for img in (BASE_IMAGE, IMAGE):
    r = subprocess.run(["docker", "image", "inspect", img, "--format", "{{.Architecture}} {{.Size}}"],
                       capture_output=True, text=True)
    print(f"   {img}: " + (f"{r.stdout.split()[0]}, {int(r.stdout.split()[1]) / 1e9:.1f} ГБ на диске"
                            if r.returncode == 0 else "не скачан/не собран"))

# ---------------------------------------------------------------- 2. репозиторий моделей
placed = prepare_repository()
print("\n2. репозиторий:", REPO.relative_to(REPO.parents[1]))
for d in sorted(p for p in REPO.iterdir() if p.is_dir()):
    files = sorted(str(f.relative_to(d)) for f in d.rglob("*") if f.is_file())
    print(f"   {d.name:17} {files}")
problems = check_repository()
print(f"   офлайн-проверка конфигов: {'OK' if not problems else problems}")

# ---------------------------------------------------------------- 3. запуск
t0 = time.perf_counter()
start_triton(args=["--strict-readiness=true", "--log-verbose=0"])
print(f"\n3. docker run → ready за {wait_ready(URL):.1f} с")
for line in logs(tail=200).splitlines():
    if any(k in line for k in ("WARNING: The NVIDIA Driver", "Triton Server Version", "successfully loaded")):
        print("   " + line.strip()[:110])

# ---------------------------------------------------------------- 4. протокол KServe v2: здоровье, метаданные, конфиг
h = httpx.Client(base_url=f"http://{URL}", timeout=30)
meta = h.get("/v2").json()
print(f"\n4. GET /v2 → {meta['name']} {meta['version']}, расширения: {', '.join(meta['extensions'][:6])}, …")
print(f"   GET /v2/health/live → {h.get('/v2/health/live').status_code}; "
      f"GET /v2/health/ready → {h.get('/v2/health/ready').status_code}")
idx = h.post("/v2/repository/index", json={}).json()
print("   POST /v2/repository/index →", [(m["name"], m.get("version"), m.get("state")) for m in idx])
mm = h.get("/v2/models/reranker_onnx").json()
print(f"   GET /v2/models/reranker_onnx → входы {[(i['name'], i['datatype'], i['shape']) for i in mm['inputs']]}, "
      f"выходы {[(o['name'], o['datatype'], o['shape']) for o in mm['outputs']]}")
cfg = h.get("/v2/models/reranker_onnx/config").json()
print(f"   …/config → max_batch_size {cfg['max_batch_size']}, dynamic_batching {cfg.get('dynamic_batching')}, "
      f"instance_group {[(g['kind'], g['count']) for g in cfg['instance_group']]}")

# ---------------------------------------------------------------- 5. «сырой» запрос: тензоры прямо в JSON
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(str(REPO / "tokenizer_rerank" / "1"))
q = "Какой вес снегового покрова для IV района?"
docs = ["Вес снегового покрова Sg для IV снегового района принимается 2.0 кПа.",
        "Высота этажа жилого здания от пола до пола — не менее 2.8 м."]
enc = tok([q, q], docs, padding=True, return_tensors="np")
body = {"inputs": [{"name": n, "shape": list(enc[n].shape), "datatype": "INT64", "data": enc[n].flatten().tolist()}
                   for n in ("input_ids", "attention_mask")],
        "outputs": [{"name": "logits"}]}
t0 = time.perf_counter()
r = h.post("/v2/models/reranker_onnx/infer", json=body).json()
print(f"\n5. POST /v2/models/reranker_onnx/infer (JSON, {len(json.dumps(body))} байт) за "
      f"{(time.perf_counter() - t0) * 1000:.0f} мс → {r['outputs'][0]['name']} {r['outputs'][0]['shape']} "
      f"= {np.round(r['outputs'][0]['data'], 3).tolist()}")
r = h.post("/v2/models/rerank/infer", json={"inputs": [
    {"name": "QUERY", "shape": [2, 1], "datatype": "BYTES", "data": [q, q]},
    {"name": "DOC", "shape": [2, 1], "datatype": "BYTES", "data": docs}]}).json()
print(f"   POST /v2/models/rerank/infer (ансамбль, строки) → SCORE = {np.round(r['outputs'][0]['data'], 3).tolist()}")
bad = h.post("/v2/models/reranker_onnx/infer", json={"inputs": body["inputs"][:1]})
print(f"   без attention_mask → HTTP {bad.status_code}: {bad.json()['error'][:90]}")

# ---------------------------------------------------------------- 6. тот же сервер по gRPC (порт 8001)
import tritonclient.grpc as tg  # noqa: E402

g = tg.InferenceServerClient("localhost:8001")
print(f"\n6. gRPC: server_live={g.is_server_live()}, model_ready(rerank)={g.is_model_ready('rerank')}, "
      f"версия {g.get_server_metadata().version}")
inp = [tg.InferInput(n, list(enc[n].shape), "INT64") for n in ("input_ids", "attention_mask")]
for i, n in zip(inp, ("input_ids", "attention_mask")):
    i.set_data_from_numpy(enc[n].astype(np.int64))
print(f"   gRPC infer reranker_onnx → {g.infer('reranker_onnx', inp).as_numpy('logits')[:, 0].round(3).tolist()}")
g.close()

if not KEEP:
    stop_triton()
    print("\nконтейнер удалён (запустите с --keep, чтобы оставить его для лабы 20.2)")
