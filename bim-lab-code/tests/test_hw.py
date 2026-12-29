"""Тесты bimai.hw: разбор nvidia-smi, формулы KV-кэша и VRAM (без GPU и без сети)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.hw import (GiB, attention_layout, best_device, dense_params_from_config, env_report,  # noqa: E402
                      estimate_vram, kv_bytes_per_token, linear_state_bytes, max_context_tokens,
                      parse_nvidia_smi_csv, precision_features)

QWEN3_06B = {"model_type": "qwen3", "hidden_size": 1024, "num_hidden_layers": 28, "num_attention_heads": 16,
             "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 3072, "vocab_size": 151936,
             "tie_word_embeddings": True, "use_cache": True}
HYBRID = {"text_config": {"model_type": "qwen3_5_text", "hidden_size": 5120, "num_hidden_layers": 8,
                          "num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256,
                          "layer_types": ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3
                          + ["full_attention"],
                          "linear_num_value_heads": 48, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                          "mamba_ssm_dtype": "float32"}}


def test_parse_nvidia_smi():
    out = "0, NVIDIA GeForce RTX 4090, 24564, 1024, 580.65.06, 8.9, 3\n1, NVIDIA H100 80GB HBM3, 81559, 0, 580.65.06, 9.0, 0\n"
    g = parse_nvidia_smi_csv(out)
    assert len(g) == 2 and g[0].name == "NVIDIA GeForce RTX 4090" and g[0].memory_total_mib == 24564
    assert g[1].compute_cap == "9.0" and g[1].utilization_pct == 0


def test_precision_features():
    assert precision_features("8.0") == {"fp16": True, "bf16": True, "fp8": False, "nvfp4": False}   # A100
    assert precision_features("8.9")["fp8"] and not precision_features("8.9")["nvfp4"]               # Ada
    assert precision_features("12.0")["nvfp4"]                                                        # RTX 5090


def test_kv_cache_dense():
    # 2 × 28 слоёв × 8 KV-голов × 128 × 2 байта = 114 688 байт на токен
    assert kv_bytes_per_token(QWEN3_06B) == 114_688
    assert kv_bytes_per_token(QWEN3_06B, kv_dtype_bytes=1) == 57_344        # FP8 KV-кэш вдвое меньше


def test_kv_cache_hybrid_counts_only_full_attention():
    assert attention_layout(HYBRID) == {"layers": 8, "full_attention": 2, "linear_attention": 6}
    assert kv_bytes_per_token(HYBRID) == 2 * 2 * 4 * 256 * 2
    assert linear_state_bytes(HYBRID) == 6 * 48 * 128 * 128 * 4


def test_encoder_has_no_kv_cache():
    assert kv_bytes_per_token({"model_type": "xlm-roberta", "num_attention_heads": 16, "hidden_size": 1024,
                               "num_hidden_layers": 24}) == 0


def test_dense_params_close_to_known():
    # Qwen3-0.6B без отдельного lm_head: ~0.596 млрд (0.44 слои + 0.156 эмбеддинги)
    assert abs(dense_params_from_config(QWEN3_06B) / 1e9 - 0.596) < 0.01
    bge_m3 = {"model_type": "xlm-roberta", "hidden_size": 1024, "num_hidden_layers": 24, "num_attention_heads": 16,
              "intermediate_size": 4096, "vocab_size": 250002, "max_position_embeddings": 8194}
    assert abs(dense_params_from_config(bge_m3) / 1e9 - 0.568) < 0.01


def test_estimate_vram_components():
    e = estimate_vram(params=8e9, bytes_per_param="fp8", kv_bytes_per_token=131072, context_tokens=8192,
                      overhead_frac=0.0, overhead_fixed_gib=0.0)
    assert abs(e.weights_gib - 8e9 / GiB) < 0.01
    assert abs(e.kv_cache_gib - 1.0) < 0.01
    assert e.fits(9.0) and not e.fits(8.0)
    off = estimate_vram(params=8e9, bytes_per_param="bf16", offloaded_params=4e9, overhead_frac=0, overhead_fixed_gib=0)
    assert abs(off.weights_gib - 8e9 / GiB) < 0.01            # половину параметров держим в RAM


def test_max_context_monotonic():
    a = max_context_tokens(24, 8e9, "fp8", 131072)
    b = max_context_tokens(48, 8e9, "fp8", 131072)
    assert 0 < a < b


def test_env_report_runs_anywhere():
    rep = env_report()
    assert rep["device"] == best_device() and rep["device"] in ("cuda", "mps", "cpu")
    assert "python" in rep and isinstance(rep["nvidia_smi"], list)
