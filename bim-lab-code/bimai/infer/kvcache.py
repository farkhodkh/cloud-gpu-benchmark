"""Калькулятор памяти инференса: веса + KV-cache (+ состояние linear attention) → сколько запросов влезет.

KV-cache на один токен:   2 (K и V) · L_attn · n_kv_heads · head_dim · bytes
  L_attn — число слоёв с полным (или скользящим) вниманием. В гибридных моделях (Qwen3-Next,
  Qwen3.5/3.8, Qwen4: 3 слоя linear attention на 1 слой full attention) кэш растёт только в full-слоях,
  а linear-слои хранят состояние фиксированного размера, не зависящее от длины контекста.

Конфиг читается из config.json на Hugging Face Hub, число параметров — из заголовков safetensors
(get_safetensors_metadata): веса не скачиваются.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

GB = 1024**3
DTYPE_BYTES = {"fp32": 4, "bf16": 2, "fp16": 2, "fp8": 1, "int8": 1, "int4": 0.5, "nvfp4": 0.5625}
# nvfp4: 4 бита + масштаб FP8 на блок из 16 значений → 4.5 бит


@dataclass
class ModelShape:
    name: str
    n_layers: int
    n_full_layers: int            # слои с KV-cache, растущим с длиной контекста
    n_sliding_layers: int
    sliding_window: int | None
    n_linear_layers: int
    n_kv_heads: int
    head_dim: int
    max_ctx: int
    n_params: int | None = None
    linear_state_elems: int = 0   # элементов состояния linear attention на слой и последовательность

    def kv_bytes_per_token(self, kv_dtype: str = "bf16") -> float:
        return 2 * self.n_full_layers * self.n_kv_heads * self.head_dim * DTYPE_BYTES[kv_dtype]

    def kv_cache_bytes(self, seq_len: int, batch: int = 1, kv_dtype: str = "bf16") -> float:
        b = DTYPE_BYTES[kv_dtype]
        full = 2 * self.n_full_layers * self.n_kv_heads * self.head_dim * seq_len * b
        win = min(seq_len, self.sliding_window or seq_len)
        sliding = 2 * self.n_sliding_layers * self.n_kv_heads * self.head_dim * win * b
        linear = self.n_linear_layers * self.linear_state_elems * 2           # состояние в bf16
        return (full + sliding + linear) * batch

    def weights_bytes(self, weight_dtype: str = "bf16") -> float:
        if self.n_params is None:
            raise ValueError("неизвестно число параметров")
        return self.n_params * DTYPE_BYTES[weight_dtype]


def shape_from_config(cfg: dict, name: str = "", n_params: int | None = None) -> ModelShape:
    tc = cfg.get("text_config", cfg)
    L = tc["num_hidden_layers"]
    n_heads = tc["num_attention_heads"]
    head_dim = tc.get("head_dim") or tc["hidden_size"] // n_heads
    kv = tc.get("num_key_value_heads") or n_heads
    types = tc.get("layer_types")
    if not types and tc.get("full_attention_interval"):
        k = tc["full_attention_interval"]
        types = ["full_attention" if (i + 1) % k == 0 else "linear_attention" for i in range(L)]
    types = types or ["full_attention"] * L
    lin_state = (tc.get("linear_num_value_heads", 0) * tc.get("linear_key_head_dim", 0)
                 * tc.get("linear_value_head_dim", 0))
    return ModelShape(
        name=name, n_layers=L,
        n_full_layers=types.count("full_attention"),
        n_sliding_layers=types.count("sliding_attention"),
        sliding_window=tc.get("sliding_window"),
        n_linear_layers=types.count("linear_attention"),
        n_kv_heads=kv, head_dim=head_dim,
        max_ctx=tc.get("max_position_embeddings", 0),
        n_params=n_params, linear_state_elems=lin_state,
    )


def load_shape(repo_id: str) -> ModelShape:
    """config.json + число параметров из заголовков safetensors, без скачивания весов."""
    from huggingface_hub import get_safetensors_metadata, hf_hub_download

    cfg = json.loads(open(hf_hub_download(repo_id, "config.json"), encoding="utf-8").read())
    try:
        n_params = sum(get_safetensors_metadata(repo_id).parameter_count.values())
    except Exception:                                   # noqa: BLE001 — репозиторий без safetensors
        n_params = None
    return shape_from_config(cfg, repo_id, n_params)


def max_concurrency(shape: ModelShape, vram_gb: float, *, weight_dtype: str = "bf16", kv_dtype: str = "bf16",
                    seq_len: int = 8192, gpu_util: float = 0.9, overhead_gb: float = 2.0) -> int:
    """Сколько последовательностей длины seq_len одновременно поместится в KV-cache.
    gpu_util — доля VRAM, которую движок забирает себе (в vLLM --gpu-memory-utilization, обычно 0.9);
    overhead_gb — активации, CUDA-графы, буферы."""
    free = vram_gb * GB * gpu_util - shape.weights_bytes(weight_dtype) - overhead_gb * GB
    per_seq = shape.kv_cache_bytes(seq_len, 1, kv_dtype)
    return max(0, int(free // per_seq))
