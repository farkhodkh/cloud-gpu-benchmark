# ch11/lab11_1_kvcache.py
"""Лаб 11.1. KV-cache и VRAM для реальных моделей: config.json и число параметров с HF Hub без скачивания весов."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

from bimai.infer.kvcache import GB, load_shape, max_concurrency

OUT = Path("runs/ch11")
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-8B", "Qwen/Qwen3-32B", "Qwen/Qwen3-30B-A3B",
          "Qwen/Qwen3.8-27B", "Qwen/Qwen4-35B-A3B"]
GPUS = {"L4 24": 24, "RTX 5090 32": 32, "A100 80": 80, "H100 80": 80, "H200 141": 141}

shapes = []
for m in MODELS:
    try:
        shapes.append(load_shape(m))
    except Exception as e:                                   # noqa: BLE001 — нет сети / нет доступа
        print(f"{m}: не удалось прочитать конфиг ({type(e).__name__})")

print(f"{'модель':20} {'слоёв':>5} {'full':>4} {'kv':>3} {'hd':>4} {'парам., B':>9} {'KV/токен':>9} "
      f"{'KV 32k':>7} {'вес bf16':>8} {'fp8':>6} {'int4':>6}")
for s in shapes:
    print(f"{s.name.split('/')[1]:20} {s.n_layers:5} {s.n_full_layers:4} {s.n_kv_heads:3} {s.head_dim:4} "
          f"{s.n_params / 1e9:9.2f} {s.kv_bytes_per_token() / 1024:7.0f}КБ "
          f"{s.kv_cache_bytes(32768) / GB:5.2f}ГБ {s.weights_bytes('bf16') / GB:6.1f}ГБ "
          f"{s.weights_bytes('fp8') / GB:4.1f}ГБ {s.weights_bytes('int4') / GB:4.1f}ГБ")

# Разбор вручную для Qwen3-8B: 2 · 36 слоёв · 8 KV-голов · 128 · 2 байта
q8 = next(s for s in shapes if s.name.endswith("Qwen3-8B"))
per_tok = 2 * q8.n_full_layers * q8.n_kv_heads * q8.head_dim * 2
print(f"\nQwen3-8B: 2·{q8.n_full_layers}·{q8.n_kv_heads}·{q8.head_dim}·2 Б = {per_tok} Б = {per_tok / 1024:.0f} КБ на токен;"
      f" 8192 токена × 16 запросов = {per_tok * 8192 * 16 / GB:.1f} ГБ (bf16), {per_tok * 8192 * 16 / 2 / GB:.1f} ГБ (fp8)")

print("\nсколько запросов по 8k токенов влезет (веса FP8, KV FP8, gpu_util 0.9, накладные 2 ГБ):")
print(f"{'модель':20}" + "".join(f"{g:>13}" for g in GPUS))
table = {}
for s in shapes:
    row = [max_concurrency(s, v, weight_dtype="fp8", kv_dtype="fp8", seq_len=8192) for v in GPUS.values()]
    table[s.name] = row
    print(f"{s.name.split('/')[1]:20}" + "".join(f"{x:13}" for x in row))

print("\nвлияние длины контекста, Qwen3-32B FP8 на H100 80 ГБ:")
q32 = next(s for s in shapes if s.name.endswith("Qwen3-32B"))
for ctx in (2048, 8192, 32768):
    print(f"  {ctx:6} токенов: {max_concurrency(q32, 80, weight_dtype='fp8', kv_dtype='fp8', seq_len=ctx):4} "
          f"запросов (KV fp8), {max_concurrency(q32, 80, weight_dtype='fp8', kv_dtype='bf16', seq_len=ctx):4} (KV bf16)")
(OUT / "kv_table.json").write_text(json.dumps(table, indent=1))
