"""Замеры инференса и единый формат результата для Benchmark Report (гл. 21, лаба 21.4).

Каждый бэкенд (PyTorch eager, torch.compile, ORT CPU/CoreML/CUDA/TensorRT EP, TensorRT, Triton) пишет
результаты в один формат — список BenchRow в JSON. report.py собирает любые такие файлы в таблицу.

    fn = lambda: session.run(None, feeds)
    row = measure(fn, backend="ort-cpu", model="reranker", precision="fp32", batch=20, seq_len=128,
                  items_per_call=20)
    save_rows([row], "runs/ch21/results/ort_cpu.json")

Почему медиана и p95, а не среднее: распределение задержек скошено вправо (сборка мусора, планировщик ОС,
троттлинг). Среднее «плывёт» от одного выброса; p50 — типичный запрос, p95 — то, что увидит каждый 20-й.
"""
from __future__ import annotations

import json
import os
import platform
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable


def pct(xs: list[float], p: float) -> float:
    """Перцентиль с линейной интерполяцией (как numpy.percentile по умолчанию)."""
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def rss_mb() -> float:
    """Пиковая резидентная память процесса, МБ (CPU-бэкенды). На GPU смотрите gpu_mem_mb."""
    try:
        import resource

        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 1e6 if platform.system() == "Darwin" else r / 1e3   # macOS — байты, Linux — КБ
    except Exception:                                                    # noqa: BLE001 — Windows
        return float("nan")


def host_info() -> str:
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        try:
            import subprocess

            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                 text=True, timeout=5).stdout.strip() or cpu
        except Exception:                                                # noqa: BLE001
            pass
    return f"{platform.system()} {platform.machine()} / {cpu} / {os.cpu_count()} CPU"


@dataclass
class BenchRow:
    backend: str                     # pytorch-eager | torch-compile | ort-cpu | ort-coreml | ort-cuda | ort-trt | trt | triton-…
    model: str                       # reranker | e5-small | intent
    precision: str                   # fp32 | fp16 | bf16 | int8-dyn | int8-qdq | fp8
    batch: int                       # пар (вопрос, пункт) или текстов за один вызов
    seq_len: int                     # длина последовательности после паддинга
    p50_ms: float
    p95_ms: float
    mean_ms: float
    throughput: float                # элементов (пар / текстов) в секунду
    mem_mb: float = float("nan")     # пиковая память: RSS для CPU, VRAM для GPU
    mem_source: str = "rss"
    device: str = "cpu"
    accuracy: dict[str, float] = field(default_factory=dict)   # mrr, recall@1, max_abs_diff, top1_agree, …
    notes: str = ""
    host: str = field(default_factory=host_info)
    run_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def measure(fn: Callable[[], Any], *, backend: str, model: str, precision: str, batch: int, seq_len: int,
            items_per_call: int | None = None, warmup: int = 3, iters: int = 30, min_seconds: float = 0.0,
            device: str = "cpu", sync: Callable[[], None] | None = None, **extra: Any) -> BenchRow:
    """Прогрев (первые вызовы — выделение памяти, ленивые инициализации, автотюнинг), затем iters замеров.
    sync — для GPU: дождаться конца асинхронной работы (torch.cuda.synchronize / cudaStreamSynchronize),
    иначе таймер покажет время постановки ядра в очередь, а не его выполнения."""
    for _ in range(warmup):
        fn()
    if sync:
        sync()
    times: list[float] = []
    t_start = time.perf_counter()
    while len(times) < iters or time.perf_counter() - t_start < min_seconds:
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        times.append(time.perf_counter() - t0)
    p50 = pct(times, 50)
    n = items_per_call or batch
    return BenchRow(backend=backend, model=model, precision=precision, batch=batch, seq_len=seq_len,
                    p50_ms=p50 * 1000, p95_ms=pct(times, 95) * 1000, mean_ms=statistics.fmean(times) * 1000,
                    throughput=n / p50, mem_mb=extra.pop("mem_mb", rss_mb()), device=device, **extra)


def save_rows(rows: list[BenchRow | dict], path: str | Path, *, append: bool = False) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [r.to_dict() if isinstance(r, BenchRow) else r for r in rows]
    if append and path.exists():
        data = json.loads(path.read_text("utf-8")) + data
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), "utf-8")
    return path


def load_rows(paths: list[str | Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in paths:
        p = Path(p)
        files = sorted(p.glob("*.json")) if p.is_dir() else [p]
        for f in files:
            d = json.loads(f.read_text("utf-8"))
            for r in d if isinstance(d, list) else [d]:
                r.setdefault("source_file", f.name)
                rows.append(r)
    return rows
