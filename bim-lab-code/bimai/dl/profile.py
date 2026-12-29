"""Профилирование и память (гл. 18).

    from bimai.dl.profile import profile_steps, memory_snapshot, reset_peak_memory
    prof = profile_steps(step_fn, "runs/ch18/prof/static", device)   # трасса для TensorBoard / Perfetto
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=12))

Память:
    CUDA — torch.cuda.memory_allocated / max_memory_allocated / memory_reserved (кэширующий аллокатор);
    MPS  — torch.mps.current_allocated_memory (тензоры) и driver_allocated_memory (всё, что взял Metal);
           пикового счётчика у MPS нет — пик меряем опросом после каждого шага;
    CPU  — пиковый RSS процесса (resource.getrusage: на macOS в байтах, на Linux в КиБ).
"""
from __future__ import annotations

import resource
import sys
import time
from pathlib import Path
from typing import Callable

import torch
from torch.profiler import ProfilerActivity, profile, schedule, tensorboard_trace_handler

MiB = 2**20


def sync(device: torch.device) -> None:
    """GPU работает асинхронно: без синхронизации таймер меряет постановку ядер в очередь, а не их работу."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def reset_peak_memory(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    elif device.type == "mps":
        torch.mps.empty_cache()


def memory_snapshot(device: torch.device) -> dict[str, float]:
    """Текущая и пиковая память в МиБ для данного устройства."""
    if device.type == "cuda":
        return {"allocated_mib": torch.cuda.memory_allocated() / MiB,
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / MiB,
                "reserved_mib": torch.cuda.memory_reserved() / MiB}
    if device.type == "mps":
        return {"allocated_mib": torch.mps.current_allocated_memory() / MiB,
                "driver_mib": torch.mps.driver_allocated_memory() / MiB}
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"peak_rss_mib": rss / MiB if sys.platform == "darwin" else rss / 1024}


def profile_steps(step_fn: Callable[[], None], out_dir: str | Path, device: torch.device, wait: int = 1,
                  warmup: int = 2, active: int = 5, record_shapes: bool = True, profile_memory: bool = True,
                  with_stack: bool = False):
    """Запускает step_fn() wait+warmup+active раз под профилировщиком.

    schedule: первые `wait` шагов не пишутся, `warmup` — пишутся и выбрасываются (прогрев аллокатора, кэшей),
    `active` — попадают в отчёт. tensorboard_trace_handler пишет *.pt.trace.json: его открывает Perfetto
    (ui.perfetto.dev) и chrome://tracing, а также плагин TensorBoard torch-tb-profiler (он устарел, см. главу).
    """
    acts = [ProfilerActivity.CPU]
    if device.type == "cuda":
        acts.append(ProfilerActivity.CUDA)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with profile(activities=acts, schedule=schedule(wait=wait, warmup=warmup, active=active, repeat=1),
                 on_trace_ready=tensorboard_trace_handler(str(out_dir)), record_shapes=record_shapes,
                 profile_memory=profile_memory, with_stack=with_stack) as prof:
        for _ in range(wait + warmup + active):
            step_fn()
            sync(device)
            prof.step()
    return prof


def time_it(fn: Callable[[], None], device: torch.device, repeat: int = 5, warmup: int = 1) -> float:
    """Медиана времени вызова fn в секундах (с синхронизацией устройства)."""
    for _ in range(warmup):
        fn()
    sync(device)
    ts = []
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        sync(device)
        ts.append(time.perf_counter() - t)
    ts.sort()
    return ts[len(ts) // 2]
