"""Triton для энкодеров NormaBIM (гл. 20): репозиторий моделей, запуск в Docker, клиенты, нагрузочный тест.

Папка серверной части — BL/triton-server (через дефис намеренно: каталог `triton/` в корне BL перекрыл бы
Python-пакет `triton` (компилятор ядер OpenAI), который ищет PyTorch, и сломал бы `import transformers`).

    prepare_repository()                                     # ONNX + tokenizer.json → model_repository/*/1/
    cid = start_triton()                                     # docker run … tritonserver (CPU на Mac)
    wait_ready("localhost:8000")
    scores = rerank_http("localhost:8000", "снеговая нагрузка", ["пункт 1", "пункт 2"])
    stats = asyncio.run(load_test("localhost:8000", "rerank", make_rerank_inputs(...), concurrency=8))
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .bench import pct

BL = Path(__file__).resolve().parents[2]
SERVER_DIR = BL / "triton-server"
REPO = SERVER_DIR / "model_repository"
REPO_GPU = SERVER_DIR / "model_repository_gpu"
IMAGE = "normabim-triton:26.11"
BASE_IMAGE = "nvcr.io/nvidia/tritonserver:26.11-py3"


# ---------------------------------------------------------------- репозиторий моделей

def _place(src: Path, dst: Path) -> None:
    """Жёсткая ссылка (мгновенно, без второй копии 470 МБ), иначе копия. Docker видит её как обычный файл
    (символическая ссылка за пределы смонтированного каталога внутри контейнера была бы битой)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def prepare_repository(repo: Path = REPO, *, reranker: Path | None = None, e5: Path | None = None,
                       e5_int8: bool = False) -> dict[str, str]:
    """Кладёт веса и токенизаторы в версии моделей. Источники — артефакты гл. 21 (реранкер) и гл. 11 (e5).
    e5 по умолчанию FP32: динамическая INT8 даёт разные числа в разных сборках ORT (косинус ~0.995 даже для
    одного и того же файла на macOS и в Linux-контейнере) — для эталонной сверки берём FP32."""
    from .export import export_reranker

    reranker = reranker or export_reranker(BL / "runs/ch21/onnx")
    if e5 is None:
        from bimai.infer.onnx_embed import export_e5, quantize_int8

        e5_32 = export_e5(BL / "runs/ch11/onnx")
        e5 = quantize_int8(e5_32) if e5_int8 else e5_32
    placed = {
        "reranker_onnx/1/model.onnx": reranker,
        "tokenizer_rerank/1/tokenizer.json": Path(reranker).parent / "tokenizer.json",
        "e5_onnx/1/model.onnx": e5,
        "tokenizer_e5/1/tokenizer.json": Path(e5).parent / "tokenizer.json",
    }
    for rel, src in placed.items():
        _place(Path(src), repo / rel)
    return {k: str(v) for k, v in placed.items()}


def prepare_gpu_repository(repo: Path = REPO_GPU, *, plan: Path | None = None) -> dict[str, str]:
    """GPU-модели (облако): TensorRT engine и тот же FP32 ONNX для ORT + TensorRT EP.
    Engine переносим только между сборками с ОДНОЙ И ТОЙ ЖЕ версией TensorRT и на той же модели GPU.
    Внимание: в NGC 26.11 у tensorrt:26.11-py3 — TensorRT 11.5.0.46, а у tritonserver:26.11-py3 — 11.5.0.61
    (проверено по release notes и $TRT_VERSION образа), поэтому engine для Triton собираем trtexec ИЗ ОБРАЗА
    TRITON (ch20/cloud/run_triton_gpu.sh → runs/ch21/trt/reranker.fp16.triton.plan)."""
    plan = plan or BL / "runs/ch21/trt/reranker.fp16.triton.plan"
    if not Path(plan).exists():
        raise FileNotFoundError(f"{plan}: сначала соберите engine trtexec из образа Triton (ch20/cloud/run_triton_gpu.sh)")
    placed = {"reranker_trt/1/model.plan": Path(plan),
              "reranker_onnx_trt/1/model.onnx": BL / "runs/ch21/onnx/reranker.fp32.onnx"}
    for rel, src in placed.items():
        _place(src, repo / rel)
    return {k: str(v) for k, v in placed.items()}


def parse_config(path: Path) -> Any:
    """config.pbtxt → ModelConfig (protobuf из tritonclient): ловит опечатки в полях ещё до запуска сервера."""
    from google.protobuf import text_format
    from tritonclient.grpc import model_config_pb2

    return text_format.Parse(Path(path).read_text("utf-8"), model_config_pb2.ModelConfig())


def check_repository(repo: Path = REPO, also: tuple[Path, ...] = ()) -> list[str]:
    """Офлайн-проверка: конфиги парсятся, у каждой модели есть версия, имена/типы входов ONNX совпадают
    с config.pbtxt, шаги ансамблей ссылаются на существующие модели и их тензоры. Возвращает список проблем."""
    import onnx

    problems: list[str] = []
    cfgs = {}
    for extra in also:                     # модели других репозиториев (Triton видит их все по имени)
        for d in (p for p in extra.iterdir() if p.is_dir()):
            cfgs[d.name] = parse_config(d / "config.pbtxt")
    for d in sorted(p for p in repo.iterdir() if p.is_dir()):
        try:
            cfgs[d.name] = cfg = parse_config(d / "config.pbtxt")
        except Exception as e:                                       # noqa: BLE001
            problems.append(f"{d.name}: config.pbtxt не парсится: {e}")
            continue
        if cfg.name and cfg.name != d.name:
            problems.append(f"{d.name}: name «{cfg.name}» ≠ имени каталога")
        versions = [v for v in d.iterdir() if v.is_dir() and v.name.isdigit()]
        if not versions:
            problems.append(f"{d.name}: нет каталога версии (1/)")
        onnx_file = d / "1" / "model.onnx"
        if cfg.backend == "onnxruntime" and onnx_file.exists():
            g = onnx.load(str(onnx_file), load_external_data=False).graph
            types = {1: "TYPE_FP32", 7: "TYPE_INT64", 6: "TYPE_INT32", 10: "TYPE_FP16"}
            graph_in = {i.name: types.get(i.type.tensor_type.elem_type, "?") for i in g.input}
            from tritonclient.grpc import model_config_pb2 as mc

            for i in cfg.input:
                dt = mc.DataType.Name(i.data_type)
                if i.name not in graph_in:
                    problems.append(f"{d.name}: вход {i.name} отсутствует в ONNX ({list(graph_in)})")
                elif graph_in[i.name] != dt:
                    problems.append(f"{d.name}: вход {i.name}: config {dt}, ONNX {graph_in[i.name]}")
    for name, cfg in cfgs.items():
        if cfg.platform != "ensemble":
            continue
        for st in cfg.ensemble_scheduling.step:
            sub = cfgs.get(st.model_name)
            if sub is None:
                problems.append(f"{name}: шаг ссылается на {st.model_name}, которой нет в этом репозитории")
                continue
            for k in st.input_map:
                if k not in {i.name for i in sub.input}:
                    problems.append(f"{name}: у {st.model_name} нет входа {k}")
            for k in st.output_map:
                if k not in {o.name for o in sub.output}:
                    problems.append(f"{name}: у {st.model_name} нет выхода {k}")
    return problems


# ---------------------------------------------------------------- Docker

def image_architectures(image: str = BASE_IMAGE) -> list[str]:
    """docker manifest inspect: для каких платформ опубликован образ (до скачивания 10+ ГБ)."""
    out = subprocess.run(["docker", "manifest", "inspect", image], capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip())
    d = json.loads(out.stdout)
    return [f"{m['platform']['os']}/{m['platform']['architecture']}" for m in d.get("manifests", [])]


def start_triton(*, name: str = "normabim-triton-lab", image: str = IMAGE, repo: Path = REPO,
                 ports: tuple[int, int, int] = (8000, 8001, 8002), args: list[str] | None = None,
                 cpus: str | None = None, gpus: bool = False) -> str:
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    cmd = ["docker", "run", "-d", "--name", name, "--shm-size", "1g",
           "-p", f"{ports[0]}:8000", "-p", f"{ports[1]}:8001", "-p", f"{ports[2]}:8002",
           "-v", f"{repo}:/models:ro"]
    if cpus:
        cmd += ["--cpus", cpus]
    if gpus:
        cmd += ["--gpus", "all"]
    cmd += [image, "tritonserver", "--model-repository=/models", *(args or [])]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def stop_triton(name: str = "normabim-triton-lab") -> None:
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)


def logs(name: str = "normabim-triton-lab", tail: int = 40) -> str:
    r = subprocess.run(["docker", "logs", "--tail", str(tail), name], capture_output=True, text=True)
    return r.stdout + r.stderr                     # баннер Triton — в stdout, журнал сервера — в stderr


def wait_ready(url: str = "localhost:8000", timeout: float = 300) -> float:
    """Ждём /v2/health/ready = 200 (все модели загружены при --strict-readiness). Возвращает секунды."""
    import httpx

    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        try:
            if httpx.get(f"http://{url}/v2/health/ready", timeout=2).status_code == 200:
                return time.perf_counter() - t0
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise TimeoutError(f"Triton не стал ready за {timeout} с")


# ---------------------------------------------------------------- клиенты

def bytes_input(mod, name: str, items: list[str]):
    """Строки → InferInput BYTES [B, 1] для tritonclient.http / .grpc / .http.aio (mod — модуль клиента)."""
    arr = np.array([s.encode("utf-8") for s in items], dtype=object).reshape(-1, 1)
    inp = mod.InferInput(name, list(arr.shape), "BYTES")
    inp.set_data_from_numpy(arr)
    return inp


def rerank_http(url: str, query: str, texts: list[str], model: str = "rerank") -> np.ndarray:
    import tritonclient.http as th

    c = th.InferenceServerClient(url)
    r = c.infer(model, [bytes_input(th, "QUERY", [query] * len(texts)), bytes_input(th, "DOC", texts)],
                outputs=[th.InferRequestedOutput("SCORE")])
    return r.as_numpy("SCORE")[:, 0]


def embed_http(url: str, texts: list[str], kind: str = "query", model: str = "embed_e5") -> np.ndarray:
    import tritonclient.http as th

    c = th.InferenceServerClient(url)
    pre = "query: " if kind == "query" else "passage: "
    r = c.infer(model, [bytes_input(th, "TEXT", [pre + t for t in texts])],
                outputs=[th.InferRequestedOutput("EMBEDDING")])
    return r.as_numpy("EMBEDDING")


async def load_test(url: str, model: str, make_inputs: Callable[[Any, int], list], *, concurrency: int,
                    n_requests: int, output: str, protocol: str = "http") -> dict[str, float]:
    """Замкнутый цикл: `concurrency` клиентов, каждый шлёт следующий запрос сразу после ответа
    (как perf_analyzer --concurrency-range). Возвращает p50/p95 задержки и запросов в секунду."""
    if protocol == "grpc":
        import tritonclient.grpc.aio as mod
    else:
        import tritonclient.http.aio as mod
    client = mod.InferenceServerClient(url=url)
    lat: list[float] = []
    errors = 0
    counter = iter(range(n_requests))

    async def worker() -> None:
        nonlocal errors
        for i in counter:
            inputs = make_inputs(mod, i)
            t0 = time.perf_counter()
            try:
                await client.infer(model, inputs, outputs=[mod.InferRequestedOutput(output)])
                lat.append(time.perf_counter() - t0)
            except Exception:                                    # noqa: BLE001
                errors += 1

    t0 = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    wall = time.perf_counter() - t0
    await client.close()
    return {"concurrency": concurrency, "requests": len(lat), "errors": errors, "p50_ms": pct(lat, 50) * 1000,
            "p95_ms": pct(lat, 95) * 1000, "rps": len(lat) / wall}


# ---------------------------------------------------------------- метрики Triton (порт 8002)

_LINE = re.compile(r'^(\w+)\{([^}]*)\}\s+([0-9.eE+-]+)$')


def scrape(url: str = "localhost:8002") -> list[tuple[str, dict[str, str], float]]:
    import httpx

    out = []
    for line in httpx.get(f"http://{url}/metrics", timeout=5).text.splitlines():
        m = _LINE.match(line)
        if m:
            labels = dict(kv.split("=", 1) for kv in re.findall(r'\w+="[^"]*"', m.group(2)))
            out.append((m.group(1), {k: v.strip('"') for k, v in labels.items()}, float(m.group(3))))
    return out


def model_stats(samples: list[tuple[str, dict, float]], model: str) -> dict[str, float]:
    """Сводка nv_inference_* по модели: запросы, исполнения (батчи), средний батч, очередь и вычисление (мкс)."""
    s: dict[str, float] = {}
    for name, labels, v in samples:
        if labels.get("model") == model and name.startswith("nv_inference_"):
            s[name] = s.get(name, 0.0) + v
    req, exe = s.get("nv_inference_request_success", 0), s.get("nv_inference_exec_count", 0)
    cnt = s.get("nv_inference_count", 0)
    return {"requests": req, "executions": exe, "inferences": cnt,
            "avg_batch": cnt / exe if exe else float("nan"),
            "avg_queue_us": s.get("nv_inference_queue_duration_us", 0) / req if req else float("nan"),
            "avg_compute_us": s.get("nv_inference_compute_infer_duration_us", 0) / req if req else float("nan")}


if __name__ == "__main__":                 # python -m bimai.trt.triton_repo [--gpu]
    import sys

    print(json.dumps(prepare_repository(), ensure_ascii=False, indent=1))
    if "--gpu" in sys.argv:
        print(json.dumps(prepare_gpu_repository(), ensure_ascii=False, indent=1))
    issues = check_repository() + (check_repository(REPO_GPU, also=(REPO,)) if "--gpu" in sys.argv else [])
    print("проблемы:", issues or "нет")
