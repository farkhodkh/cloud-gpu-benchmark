"""Стенд (гл. 01): отчёт об окружении и оценка памяти GPU под модель.

    from bimai.hw import env_report, best_device, estimate_vram
    print(env_report())                 # Python, torch, CUDA/MPS, видеокарты из nvidia-smi
    est = estimate_vram(params=27.8e9, bytes_per_param=1, kv_bytes_per_token=65536, context_tokens=32768)

Модуль не требует GPU: на Mac он находит MPS, на машине без ускорителя — CPU.
"""
from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from typing import Any

GiB = 1024**3

# Байт на параметр для разных форматов весов. INT4/NVFP4/MXFP4 хранят ещё масштабы групп,
# поэтому реальный расход чуть больше 0.5 байта; 0.56 — типичная оценка для групп по 16–32 значения.
BYTES_PER_PARAM: dict[str, float] = {
    "fp32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.56,
    "nvfp4": 0.56,
}


# ---------------------------------------------------------------- устройства


def best_device() -> str:
    """'cuda' на NVIDIA, 'mps' на Apple Silicon, иначе 'cpu'."""
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class GpuInfo:
    index: int
    name: str
    memory_total_mib: int
    memory_used_mib: int
    driver_version: str
    compute_cap: str = ""
    utilization_pct: int | None = None


_SMI_FIELDS = "index,name,memory.total,memory.used,driver_version,compute_cap,utilization.gpu"


def parse_nvidia_smi_csv(text: str) -> list[GpuInfo]:
    """Разбор вывода `nvidia-smi --query-gpu=<_SMI_FIELDS> --format=csv,noheader,nounits`."""
    gpus = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        util = parts[6] if len(parts) > 6 else ""
        gpus.append(GpuInfo(
            index=int(parts[0]), name=parts[1],
            memory_total_mib=int(float(parts[2])), memory_used_mib=int(float(parts[3])),
            driver_version=parts[4], compute_cap=parts[5] if len(parts) > 5 else "",
            utilization_pct=int(float(util)) if util and util.replace(".", "").isdigit() else None,
        ))
    return gpus


def nvidia_smi() -> list[GpuInfo]:
    """Видеокарты по данным nvidia-smi; пустой список, если утилиты нет (Mac, CPU-сервер)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run([exe, f"--query-gpu={_SMI_FIELDS}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    return parse_nvidia_smi_csv(out)


def env_report() -> dict[str, Any]:
    """Что установлено и что видит PyTorch. Безопасно вызывать на любой машине."""
    rep: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "device": best_device(),
        "nvidia_smi": [asdict(g) for g in nvidia_smi()],
    }
    try:
        import torch

        rep["torch"] = torch.__version__
        rep["torch_cuda_build"] = torch.version.cuda          # None у сборок для CPU/MPS
        rep["cuda_available"] = torch.cuda.is_available()
        rep["mps_available"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        if torch.cuda.is_available():
            rep["cudnn"] = torch.backends.cudnn.version()
            rep["nccl"] = ".".join(map(str, torch.cuda.nccl.version())) if hasattr(torch.cuda, "nccl") else None
            rep["cuda_devices"] = []
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                cc = (p.major, p.minor)
                rep["cuda_devices"].append({
                    "index": i, "name": p.name, "vram_gib": round(p.total_memory / GiB, 1),
                    "compute_capability": f"{p.major}.{p.minor}",
                    "bf16": cc >= (8, 0), "fp8": cc >= (8, 9), "nvfp4": cc >= (10, 0),
                })
    except ImportError:
        rep["torch"] = None
    for mod in ("transformers", "sentence_transformers", "accelerate", "vllm"):
        try:
            rep[mod] = __import__(mod).__version__
        except ImportError:
            rep[mod] = None
    return rep


def precision_features(compute_capability: str) -> dict[str, bool]:
    """Какие форматы тензорные ядра поддерживают аппаратно (по compute capability, 'major.minor')."""
    major, minor = (int(x) for x in compute_capability.split("."))
    cc = (major, minor)
    return {
        "fp16": cc >= (7, 0),
        "bf16": cc >= (8, 0),          # Ampere и новее
        "fp8": cc >= (8, 9),           # Ada (8.9), Hopper (9.0), Blackwell
        "nvfp4": cc >= (10, 0),        # Blackwell: 10.x (B200), 12.x (RTX 50, RTX PRO 6000, DGX Spark)
    }


# ---------------------------------------------------------------- оценка памяти


def _text_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    """У мультимодальных моделей (Qwen3.8, Qwen4) параметры языковой части лежат в text_config."""
    return cfg.get("text_config", cfg)


def attention_layout(cfg: dict[str, Any]) -> dict[str, int]:
    """Сколько слоёв с полным вниманием (растущий KV-кэш), а сколько с линейным (фиксированное состояние)."""
    t = _text_cfg(cfg)
    n = int(t["num_hidden_layers"])
    types = t.get("layer_types")
    if types:
        full = sum(1 for x in types if x in ("full_attention", "sliding_attention", "attention"))
        linear = sum(1 for x in types if x == "linear_attention")
    else:
        full, linear = n, 0
    return {"layers": n, "full_attention": full, "linear_attention": linear}


def kv_bytes_per_token(cfg: dict[str, Any], kv_dtype_bytes: float = 2.0) -> int:
    """KV-кэш на один токен: 2 (K и V) × слои с вниманием × KV-головы × размер головы × байт.

    Для энкодеров (BERT, XLM-R) кэша нет — возвращаем 0."""
    t = _text_cfg(cfg)
    if t.get("model_type", "") in ("bert", "xlm-roberta", "roberta") or not t.get("use_cache", True):
        return 0
    heads = int(t["num_attention_heads"])
    kv_heads = int(t.get("num_key_value_heads", heads))
    head_dim = int(t.get("head_dim") or t["hidden_size"] // heads)
    full = attention_layout(cfg)["full_attention"]
    return int(2 * full * kv_heads * head_dim * kv_dtype_bytes)


def linear_state_bytes(cfg: dict[str, Any]) -> int:
    """Состояние слоёв линейного внимания (Gated DeltaNet) на одну последовательность — не зависит от длины.
    Матрица K×V на каждую голову значений, хранится в fp32 (поле mamba_ssm_dtype)."""
    t = _text_cfg(cfg)
    lin = attention_layout(cfg)["linear_attention"]
    if not lin:
        return 0
    v_heads = int(t.get("linear_num_value_heads", 0))
    k_dim = int(t.get("linear_key_head_dim", 0))
    v_dim = int(t.get("linear_value_head_dim", 0))
    elem = 4 if str(t.get("mamba_ssm_dtype", "float32")) == "float32" else 2
    return lin * v_heads * k_dim * v_dim * elem


def dense_params_from_config(cfg: dict[str, Any]) -> int:
    """Грубый подсчёт параметров плотного трансформера по config.json (если нет метаданных safetensors).
    Учитывает эмбеддинги, внимание (с GQA), MLP и выходной слой; нормы и смещения игнорирует."""
    t = _text_cfg(cfg)
    h, n, v = int(t["hidden_size"]), int(t["num_hidden_layers"]), int(t["vocab_size"])
    heads = int(t["num_attention_heads"])
    kv = int(t.get("num_key_value_heads", heads))
    hd = int(t.get("head_dim") or h // heads)
    inter = int(t["intermediate_size"])
    attn = h * heads * hd * 2 + h * kv * hd * 2                     # Q, O + K, V
    is_encoder = t.get("model_type") in ("bert", "xlm-roberta", "roberta")
    mlp = 2 * h * inter if is_encoder else 3 * h * inter            # энкодер: up+down; SwiGLU: gate+up+down
    emb = v * h + (int(t.get("max_position_embeddings", 0)) * h if is_encoder else 0)
    head = 0 if (is_encoder or t.get("tie_word_embeddings", cfg.get("tie_word_embeddings", False))) else v * h
    return n * (attn + mlp) + emb + head


@dataclass
class VramEstimate:
    weights_gib: float
    kv_cache_gib: float
    state_gib: float
    overhead_gib: float
    total_gib: float
    details: dict[str, Any] = field(default_factory=dict)

    def fits(self, vram_gib: float) -> bool:
        return self.total_gib <= vram_gib


def estimate_vram(
    params: float,
    bytes_per_param: float | str = "bf16",
    kv_bytes_per_token: int = 0,
    context_tokens: int = 4096,
    batch: int = 1,
    state_bytes_per_seq: int = 0,
    overhead_frac: float = 0.10,
    overhead_fixed_gib: float = 0.5,
    offloaded_params: float = 0,
) -> VramEstimate:
    """Память под инференс: веса + KV-кэш + состояние линейных слоёв + накладные расходы.

    params            — ВСЕ параметры модели (у MoE в памяти должны быть все эксперты, а не только активные);
    bytes_per_param   — число или ключ BYTES_PER_PARAM ('bf16', 'fp8', 'int4', ...);
    offloaded_params  — параметры, которые держат в RAM, а не в VRAM (например, n-gram-эмбеддинги Qwen4);
    overhead          — активации, буферы CUDA-контекста и фрагментация: доля от весов + константа.
    """
    bpp = BYTES_PER_PARAM[bytes_per_param] if isinstance(bytes_per_param, str) else float(bytes_per_param)
    weights = (params - offloaded_params) * bpp / GiB
    kv = kv_bytes_per_token * context_tokens * batch / GiB
    state = state_bytes_per_seq * batch / GiB
    overhead = weights * overhead_frac + overhead_fixed_gib
    total = weights + kv + state + overhead
    r = lambda x: round(x, 2)  # noqa: E731
    return VramEstimate(r(weights), r(kv), r(state), r(overhead), r(total), details={
        "params_b": round(params / 1e9, 2), "bytes_per_param": bpp,
        "kv_bytes_per_token": kv_bytes_per_token, "context_tokens": context_tokens, "batch": batch,
    })


def max_context_tokens(vram_gib: float, params: float, bytes_per_param: float | str, kv_bytes_per_token: int,
                       batch: int = 1, **kw: Any) -> int:
    """Сколько токенов контекста (на одну последовательность) поместится в VRAM после весов."""
    base = estimate_vram(params, bytes_per_param, kv_bytes_per_token, 0, batch, **kw).total_gib
    if kv_bytes_per_token == 0:
        return 0
    free = (vram_gib - base) * GiB
    return max(0, int(free / (kv_bytes_per_token * batch)))
