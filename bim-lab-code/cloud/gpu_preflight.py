"""Проверка окружения перед GPU-лабой (глава 00, облачный GPU-стенд).

    python cloud/gpu_preflight.py --profile pytorch      # pytorch | vllm | triton | tensorrt | qlora | all
    python cloud/gpu_preflight.py --profile all --json   # машиночитаемый отчёт

Работает на любой машине. На облачном инстансе с NVIDIA проверяет: GPU, compute capability, VRAM,
драйвер, CUDA (драйвер и сборка PyTorch), Docker и NVIDIA runtime, версии TensorRT / ONNX Runtime /
Triton-клиента. На Mac честно сообщает «нет NVIDIA GPU» — это ожидаемо: Mac у нас клиент, а не GPU-сервер.

Коды выхода: 0 — все обязательные проверки PASS (WARN допустимы); 1 — есть FAIL;
2 — NVIDIA GPU на этой машине нет (клиентская машина: запустите скрипт на облачном инстансе).

Пороги профилей взяты из официальных матриц (проверено 2026-12-22):
- CUDA 13.x: minor version compatibility с драйвером >= 580; полный набор возможностей CUDA 13.5 — ветка R620
  (CUDA Toolkit Release Notes, табл. 2–3);
- vLLM: compute capability >= 7.5 (docs.vllm.ai, GPU installation);
- Triton 26.11 и TensorRT 11.5: compute capability >= 7.5 (release notes / support matrix);
- FP8 — CC >= 8.9 (Ada, Hopper, Blackwell), NVFP4 — CC >= 10.0 (Blackwell), bf16 — CC >= 8.0.
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from typing import Callable

PASS, WARN, FAIL, INFO = "PASS", "WARN", "FAIL", "INFO"

# ------------------------------------------------------------------ профили требований


@dataclass(frozen=True)
class Profile:
    name: str
    purpose: str
    min_cc: tuple[int, int]             # минимальная compute capability
    min_vram_gib: float                 # минимум VRAM в GiB, как его показывает nvidia-smi (карта «24 GB» = 22–24 GiB)
    min_driver: int = 580               # CUDA 13.x minor version compatibility
    rec_driver: int = 620               # ветка драйвера CUDA 13.5 (образы NGC 26.11, PyTorch cu135)
    need_torch_cuda: bool = False       # нужен ли PyTorch с CUDA в текущем Python
    need_docker_gpu: bool = False       # нужен ли Docker с NVIDIA runtime
    packages: tuple[str, ...] = ()      # желательные Python-пакеты (WARN, если нет)
    notes: tuple[str, ...] = ()


PROFILES: dict[str, Profile] = {
    "pytorch": Profile(
        "pytorch", "PyTorch на GPU: эмбеддинги, обучение (гл. 01, 04, 18)",
        min_cc=(7, 5), min_vram_gib=8, need_torch_cuda=True,
        notes=("колёса torch 2.16: cu132 / cu134 / cu135 на download.pytorch.org",)),
    "vllm": Profile(
        "vllm", "vLLM OpenAI-совместимый сервер (гл. 11.4, 14)",
        min_cc=(7, 5), min_vram_gib=22, need_docker_gpu=True,
        notes=("FP8-чекпойнты и --kv-cache-dtype fp8 требуют CC >= 8.9",)),
    "triton": Profile(
        "triton", "NVIDIA Triton Inference Server в контейнере NGC 26.11 (гл. 20)",
        min_cc=(7, 5), min_vram_gib=14, need_docker_gpu=True, packages=("tritonclient",),
        notes=("nvcr.io/nvidia/tritonserver:26.11-py3 — CUDA 13.5.0, Triton 2.75, TensorRT 11.5, ORT 1.31.1",)),
    "tensorrt": Profile(
        "tensorrt", "ONNX → TensorRT, ORT TensorRT/CUDA EP (гл. 11.3, 21)",
        min_cc=(7, 5), min_vram_gib=14, need_docker_gpu=True, packages=("onnxruntime-gpu", "tensorrt"),
        notes=("движок TensorRT привязан к GPU и версии TensorRT: собирайте на той же карте, где обслуживаете",)),
    "qlora": Profile(
        "qlora", "QLoRA (bitsandbytes NF4 + bf16) Qwen3-8B (гл. 10.3, 19)",
        min_cc=(8, 0), min_vram_gib=14, need_torch_cuda=True, packages=("bitsandbytes", "peft", "trl"),
        notes=("bf16-вычисления нужны CC >= 8.0 (A100, Ada, Hopper, Blackwell); оценка пика — ~10 ГБ (лаба 10.3)",)),
}

# ------------------------------------------------------------------ сбор фактов


@dataclass
class Gpu:
    index: int
    name: str
    compute_cap: str
    driver: str
    vram_mib: int
    util_pct: int | None = None


@dataclass
class Facts:
    os: str = ""
    machine: str = ""
    python: str = ""
    gpus: list[Gpu] = field(default_factory=list)
    driver_cuda: str | None = None       # максимальная CUDA, которую поддерживает драйвер (шапка nvidia-smi)
    torch: str | None = None
    torch_cuda_build: str | None = None  # CUDA, с которой собрано колесо PyTorch
    torch_cuda_available: bool = False
    torch_mps_available: bool = False
    docker: str | None = None
    docker_runtimes: list[str] = field(default_factory=list)
    nvidia_ctk: str | None = None
    packages: dict[str, str | None] = field(default_factory=dict)
    ort_providers: list[str] = field(default_factory=list)


Runner = Callable[[list[str]], str | None]

SMI_QUERY = "index,name,compute_cap,driver_version,memory.total,utilization.gpu"
OPTIONAL_PACKAGES = ("onnxruntime", "onnxruntime-gpu", "tensorrt", "tritonclient", "vllm", "bitsandbytes",
                     "peft", "trl", "transformers")


def run(cmd: list[str], timeout: float = 15) -> str | None:
    """Выполнить команду; None, если её нет или она упала (никаких исключений наружу)."""
    if not shutil.which(cmd[0]):
        return None
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def parse_smi_query(text: str) -> list[Gpu]:
    """Разбор `nvidia-smi --query-gpu=<SMI_QUERY> --format=csv,noheader,nounits`."""
    gpus = []
    for line in (text or "").strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 5 or not p[0].isdigit():
            continue
        util = p[5] if len(p) > 5 else ""
        gpus.append(Gpu(index=int(p[0]), name=p[1], compute_cap=p[2], driver=p[3],
                        vram_mib=int(float(p[4])),
                        util_pct=int(float(util)) if re.fullmatch(r"\d+(\.\d+)?", util) else None))
    return gpus


def parse_smi_cuda(header: str) -> str | None:
    """Версия CUDA из шапки `nvidia-smi`: «CUDA Version: 13.5» → '13.5'."""
    m = re.search(r"CUDA Version:\s*([\d.]+)", header or "")
    return m.group(1) if m else None


def parse_docker_runtimes(text: str) -> list[str]:
    """`docker info --format '{{json .Runtimes}}'` → список имён рантаймов."""
    try:
        return sorted(json.loads(text).keys())
    except (ValueError, AttributeError, TypeError):
        return []


def pkg_version(name: str) -> str | None:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def collect(runner: Runner = run, with_torch: bool = True) -> Facts:
    f = Facts(os=platform.platform(), machine=platform.machine(), python=sys.version.split()[0])
    q = runner(["nvidia-smi", f"--query-gpu={SMI_QUERY}", "--format=csv,noheader,nounits"])
    f.gpus = parse_smi_query(q or "")
    if f.gpus:
        f.driver_cuda = parse_smi_cuda(runner(["nvidia-smi"]) or "")
    if with_torch:
        try:
            import torch

            f.torch = torch.__version__
            f.torch_cuda_build = torch.version.cuda
            f.torch_cuda_available = bool(torch.cuda.is_available())
            f.torch_mps_available = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        except ImportError:
            pass
    dv = runner(["docker", "version", "--format", "{{.Server.Version}}"])
    f.docker = dv.strip() if dv else None
    if f.docker:
        f.docker_runtimes = parse_docker_runtimes(runner(["docker", "info", "--format", "{{json .Runtimes}}"]) or "")
    ctk = runner(["nvidia-ctk", "--version"])
    f.nvidia_ctk = ctk.strip().splitlines()[0] if ctk else None
    f.packages = {p: pkg_version(p) for p in OPTIONAL_PACKAGES}
    if f.packages.get("onnxruntime") or f.packages.get("onnxruntime-gpu"):
        try:
            import onnxruntime as ort

            f.ort_providers = list(ort.get_available_providers())
        except Exception:  # noqa: BLE001 — сломанная установка ORT не должна ронять проверку
            pass
    return f

# ------------------------------------------------------------------ проверки


@dataclass
class Check:
    status: str
    name: str
    detail: str


def cc_tuple(cc: str) -> tuple[int, int]:
    try:
        a, b = cc.split(".")
        return int(a), int(b)
    except ValueError:
        return (0, 0)


def driver_major(v: str) -> int:
    m = re.match(r"(\d+)", v or "")
    return int(m.group(1)) if m else 0


def precision(cc: tuple[int, int]) -> list[str]:
    out = ["fp16"] if cc >= (7, 0) else []
    out += ["bf16"] if cc >= (8, 0) else []
    out += ["fp8"] if cc >= (8, 9) else []
    out += ["nvfp4"] if cc >= (10, 0) else []
    return out


def evaluate(f: Facts, prof: Profile) -> list[Check]:
    """Сравнить факты с профилем. Никаких побочных эффектов — функция чистая (её проверяют тесты)."""
    cs: list[Check] = [Check(INFO, "ОС / Python", f"{f.os} / Python {f.python}")]
    if not f.gpus:
        cs.append(Check(FAIL, "NVIDIA GPU",
                        "нет NVIDIA GPU (nvidia-smi не найден или не видит карт). На Mac это нормально: "
                        "запустите проверку на облачном инстансе (см. 00-облачный-GPU-стенд.md)"))
        if f.torch_mps_available:
            cs.append(Check(INFO, "ускоритель", "Apple MPS доступен — подходит для CPU/MPS-частей лаб"))
        return cs + _software_checks(f, prof, gpu_present=False)

    g = max(f.gpus, key=lambda x: x.vram_mib)
    cc = cc_tuple(g.compute_cap)
    vram = g.vram_mib / 1024
    cs.append(Check(INFO, "GPU", f"{len(f.gpus)} шт.; лучшая: {g.name}, CC {g.compute_cap}, "
                                 f"{vram:.1f} GiB, форматы {precision(cc)}"))
    need = ".".join(map(str, prof.min_cc))
    cs.append(Check(PASS if cc >= prof.min_cc else FAIL, "compute capability",
                    f"{g.compute_cap} (нужно >= {need})"))
    cs.append(Check(PASS if vram >= prof.min_vram_gib else FAIL, "VRAM",
                    f"{vram:.1f} GiB (нужно >= {prof.min_vram_gib:g} GiB)"))
    dm = driver_major(g.driver)
    if dm < prof.min_driver:
        st, why = FAIL, f"< {prof.min_driver}: CUDA 13.x не запустится"
    elif dm < prof.rec_driver:
        st, why = WARN, (f"работает через minor version compatibility; для образов CUDA 13.5 (NGC 26.11, "
                         f"torch cu135) рекомендуется R{prof.rec_driver}+ — PTX JIT и новые функции не доступны")
    else:
        st, why = PASS, f">= R{prof.rec_driver}"
    cs.append(Check(st, "драйвер", f"{g.driver}; {why}"))
    if f.driver_cuda:
        cs.append(Check(INFO, "CUDA драйвера", f"до {f.driver_cuda} (шапка nvidia-smi)"))
    if g.util_pct and g.util_pct > 10:
        cs.append(Check(WARN, "загрузка GPU", f"{g.util_pct} % — карта уже занята другим процессом?"))
    if prof.name == "vllm" and cc < (8, 9):
        cs.append(Check(WARN, "FP8", "CC < 8.9: FP8-чекпойнты не пойдут аппаратно — берите AWQ/GPTQ INT4 или bf16"))
    return cs + _software_checks(f, prof, gpu_present=True)


def _software_checks(f: Facts, prof: Profile, gpu_present: bool) -> list[Check]:
    cs: list[Check] = []
    if f.torch is None:
        cs.append(Check(FAIL if prof.need_torch_cuda else INFO, "PyTorch", "не установлен"))
    else:
        build = f.torch_cuda_build or "нет (сборка CPU/MPS)"
        if prof.need_torch_cuda:
            ok = f.torch_cuda_available
            hint = "" if ok else (" — поставьте колесо CUDA: pip install torch --index-url "
                                  "https://download.pytorch.org/whl/cu135" if gpu_present else "")
            cs.append(Check(PASS if ok else FAIL, "PyTorch + CUDA",
                            f"torch {f.torch}, CUDA сборки {build}, cuda.is_available()={ok}{hint}"))
        else:
            cs.append(Check(INFO, "PyTorch", f"torch {f.torch}, CUDA сборки {build}"))
        if f.torch_cuda_build and f.driver_cuda:
            tb, dc = _ver(f.torch_cuda_build), _ver(f.driver_cuda)
            if tb[:1] > dc[:1]:     # другая major-версия CUDA: minor version compatibility не спасает
                cs.append(Check(FAIL, "torch ↔ драйвер",
                                f"torch собран с CUDA {f.torch_cuda_build}, драйвер поддерживает до {f.driver_cuda}: "
                                "обновите драйвер или поставьте колесо под CUDA своей major-версии"))
            elif tb > dc:
                cs.append(Check(WARN, "torch ↔ драйвер",
                                f"torch CUDA {f.torch_cuda_build} новее драйвера ({f.driver_cuda}): работает через "
                                "minor version compatibility, без PTX JIT"))
    nvidia_rt = "nvidia" in f.docker_runtimes
    if prof.need_docker_gpu:
        if not f.docker:
            cs.append(Check(FAIL, "Docker", "не найден (или демон не запущен). Ubuntu: cloud/bootstrap_ubuntu.sh; "
                                            "на Runpod/Vast.ai под уже является контейнером — выберите образ при создании"))
        elif not nvidia_rt:
            st = FAIL if gpu_present else WARN
            cs.append(Check(st, "Docker + NVIDIA runtime",
                            f"Docker {f.docker}, рантаймы {f.docker_runtimes or '—'}: нет 'nvidia' → "
                            "nvidia-ctk runtime configure --runtime=docker && systemctl restart docker"))
        else:
            cs.append(Check(PASS, "Docker + NVIDIA runtime", f"Docker {f.docker}, рантаймы {f.docker_runtimes}"))
    else:
        cs.append(Check(INFO, "Docker", f"{f.docker or 'нет'}; nvidia runtime: {'да' if nvidia_rt else 'нет'}"))
    if f.nvidia_ctk:
        cs.append(Check(INFO, "NVIDIA Container Toolkit", f.nvidia_ctk))
    for p in prof.packages:
        alt = {"onnxruntime-gpu": ("onnxruntime-gpu", "onnxruntime")}.get(p, (p,))
        found = next(((a, f.packages[a]) for a in alt if f.packages.get(a)), None)
        cs.append(Check(INFO if found else WARN, f"пакет {p}",
                        f"{found[0]} {found[1]}" if found else
                        "не установлен в этом Python (в лабе он берётся из закреплённого Docker-образа)"))
    if f.ort_providers:
        cs.append(Check(INFO, "ORT providers", ", ".join(f.ort_providers)))
    for n in prof.notes:
        cs.append(Check(INFO, "заметка", n))
    return cs


def _ver(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:2])


def verdict(checks: list[Check], gpu_present: bool) -> int:
    if not gpu_present:
        return 2
    return 1 if any(c.status == FAIL for c in checks) else 0

# ------------------------------------------------------------------ вывод


def render(f: Facts, results: dict[str, list[Check]]) -> str:
    lines = ["=== Факты ===",
             f"ОС            {f.os} ({f.machine})",
             f"Python        {f.python}",
             f"PyTorch       {f.torch or '—'} (CUDA сборки: {f.torch_cuda_build or '—'}, "
             f"cuda={f.torch_cuda_available}, mps={f.torch_mps_available})",
             f"GPU           " + ("; ".join(f"{g.name} CC {g.compute_cap} {g.vram_mib/1024:.0f} GiB драйвер {g.driver}"
                                          for g in f.gpus) or "нет NVIDIA GPU"),
             f"Docker        {f.docker or '—'} (рантаймы: {', '.join(f.docker_runtimes) or '—'})",
             "пакеты        " + ", ".join(f"{k} {v}" for k, v in f.packages.items() if v)]
    for name, cs in results.items():
        p = PROFILES[name]
        lines.append(f"\n=== Профиль {name}: {p.purpose} ===")
        lines += [f"[{c.status:4}] {c.name}: {c.detail}" for c in cs]
        fails = sum(c.status == FAIL for c in cs)
        warns = sum(c.status == WARN for c in cs)
        head = "нет NVIDIA GPU (клиентская машина)" if not f.gpus else ("FAIL" if fails else "PASS")
        lines.append(f"итог: {head} (FAIL {fails}, WARN {warns})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profile", default="pytorch", choices=[*PROFILES, "all"])
    ap.add_argument("--json", action="store_true", help="вывести JSON вместо текста")
    a = ap.parse_args(argv)
    names = list(PROFILES) if a.profile == "all" else [a.profile]
    f = collect()
    results = {n: evaluate(f, PROFILES[n]) for n in names}
    codes = [verdict(cs, bool(f.gpus)) for cs in results.values()]
    code = 2 if not f.gpus else max(codes)
    if a.json:
        print(json.dumps({"facts": asdict(f), "results": {n: [asdict(c) for c in cs] for n, cs in results.items()},
                          "exit_code": code}, ensure_ascii=False, indent=2))
    else:
        print(render(f, results))
        print({0: "\nготово: окружение подходит", 1: "\nесть FAIL: исправьте до начала лабы",
               2: "\nнет NVIDIA GPU: это клиентская машина. Запустите на облачном инстансе."}[code])
    return code


if __name__ == "__main__":
    sys.exit(main())
