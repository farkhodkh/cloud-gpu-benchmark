# ch01/lab01_2_vram_calc.py
"""Лаба 01.2. Калькулятор VRAM для реальных моделей проекта.

Скачиваем только config.json (килобайты) и метаданные safetensors — веса не трогаем.
Считаем: веса в BF16 / FP8 / INT4, KV-кэш на 32K токенов, состояние линейных слоёв, накладные расходы;
сравниваем с картами из таблицы главы.

    python ch01/lab01_2_vram_calc.py
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

from bimai.hw import (attention_layout, dense_params_from_config, estimate_vram, kv_bytes_per_token,  # noqa: E402
                      linear_state_bytes, max_context_tokens)

MODELS = ["Qwen/Qwen3-8B", "Qwen/Qwen3-0.6B", "Qwen/Qwen3.8-27B", "Qwen/Qwen4-35B-A3B", "BAAI/bge-m3"]
GPUS = {"RTX 4090": 24, "L4": 24, "RTX 5090": 32, "L40S": 48, "A100 80G": 80, "H100": 80,
        "RTX PRO 6000": 96, "DGX Spark": 128, "H200": 141}
FP8_REPOS = {"Qwen/Qwen3.8-27B": "Qwen/Qwen3.8-27B-FP8", "Qwen/Qwen4-35B-A3B": "Qwen/Qwen4-35B-A3B-FP8"}
CONTEXT = 32_768
GiB_PER_GB = 1e9 / 1024**3          # паспортные ГБ видеокарт → ГиБ


def load(repo: str) -> tuple[dict, int, str]:
    cfg = json.loads(Path(hf_hub_download(repo, "config.json")).read_text())
    st = HfApi().model_info(repo).safetensors
    if st is not None:
        return cfg, st.total, "safetensors"
    return cfg, dense_params_from_config(cfg), "по config.json"


def main() -> None:
    rows = []
    for repo in MODELS:
        cfg, params, src = load(repo)
        t = cfg.get("text_config", cfg)
        lay = attention_layout(cfg)
        kv = kv_bytes_per_token(cfg)
        state = linear_state_bytes(cfg)
        print(f"\n=== {repo} ({t['model_type']}) ===")
        print(f"параметры: {params / 1e9:.2f} млрд ({src})")
        if "num_experts" in t:
            print(f"MoE: {t['num_experts']} экспертов, активно {t['num_experts_per_tok']} на токен; "
                  f"в памяти держим ВСЕ эксперты")
        if t.get("ngram_vocab_size_base"):
            print("n-gram-эмбеддинги: по карточке модели 20 млрд параметров — таблица поиска, её можно держать в RAM")
        if t.get("model_type") not in ("xlm-roberta", "bert"):
            calc = dense_params_from_config(cfg) if not lay["linear_attention"] and "num_experts" not in t else None
            if calc:
                print(f"проверка формулой по config: {calc / 1e9:.3f} млрд (без отдельного lm_head)")
        print(f"слои: {lay['layers']}, полное внимание: {lay['full_attention']}, линейное: {lay['linear_attention']}")
        print(f"KV-кэш: {kv / 1024:.1f} КиБ/токен (bf16); состояние линейных слоёв: {state / 2**20:.1f} МиБ/последовательность")
        offl = 20e9 if t.get("ngram_vocab_size_base") else 0
        for fmt in ("bf16", "fp8", "int4"):
            e = estimate_vram(params, fmt, kv, CONTEXT, state_bytes_per_seq=state)
            line = (f"  {fmt:5s} веса {e.weights_gib:7.1f} + KV@32K {e.kv_cache_gib:5.2f} + состояние {e.state_gib:4.2f}"
                    f" + накл. {e.overhead_gib:5.1f} = {e.total_gib:7.1f} ГиБ")
            if offl:
                e2 = estimate_vram(params, fmt, kv, CONTEXT, state_bytes_per_seq=state, offloaded_params=offl)
                line += f"   (n-gram в RAM: {e2.total_gib:.1f} ГиБ)"
                e = e2
            print(line)
            fits = [g for g, gb in GPUS.items() if e.fits(gb * GiB_PER_GB)]
            rows.append((repo.split("/")[1], fmt, e.total_gib, fits[0] if fits else "—"))
        if repo in FP8_REPOS:
            info = HfApi().model_info(FP8_REPOS[repo], files_metadata=True)
            size = sum(f.size or 0 for f in info.siblings if f.rfilename.endswith(".safetensors"))
            print(f"  реальный чекпойнт {FP8_REPOS[repo]}: {size / 2**30:.1f} ГиБ на диске; в BF16 оставлено "
                  f"{info.safetensors.parameters.get('BF16', 0) / 1e9:.2f} млрд параметров")
        if kv:
            ctx = max_context_tokens(48 * GiB_PER_GB, params - offl, "fp8", kv, state_bytes_per_seq=state)
            limit = int(t.get("max_position_embeddings", ctx))
            note = f" → упор в max_position_embeddings = {limit:,}" if ctx > limit else ""
            print(f"  память L40S 48 ГБ при FP8-весах хватит на {ctx:,} токенов KV-кэша{note}".replace(",", " "))

    print("\n=== Сводка: минимальная карта из списка (одна GPU, контекст 32K, batch 1) ===")
    print(f"{'модель':20s} {'формат':6s} {'ГиБ':>7s}  карта")
    for name, fmt, tot, gpu in rows:
        print(f"{name:20s} {fmt:6s} {tot:7.1f}  {gpu}")
    out = Path("runs/ch01")
    out.mkdir(parents=True, exist_ok=True)
    (out / "vram.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
