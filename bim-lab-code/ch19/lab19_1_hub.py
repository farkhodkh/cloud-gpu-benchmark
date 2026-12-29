"""Лаб 19.1. Hub и загрузка: закреплённая ревизия, конфиг, safetensors без загрузки весов, офлайн-режим, Auto-классы.

    python ch19/lab19_1_hub.py
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.hf import BASE_MODEL, BASE_REVISION, quiet  # noqa: E402
from bimai.hf.hub import cache_report, fetch, hf_env, safetensors_summary  # noqa: E402


def main() -> None:
    quiet()
    from huggingface_hub import HfApi

    print("== 1. Репозиторий на Hub: ветки, теги, история ==")
    api = HfApi()
    info = api.model_info(BASE_MODEL, files_metadata=True)
    print(f"{BASE_MODEL}: main → {info.sha[:12]}, library={info.library_name}, pipeline={info.pipeline_tag}, "
          f"license={(info.card_data or {}).get('license')}")
    refs = api.list_repo_refs(BASE_MODEL)
    print("ветки:", [b.name for b in refs.branches], "теги:", [t.name for t in refs.tags] or "нет")
    for c in api.list_repo_commits(BASE_MODEL)[:4]:
        print(f"  {c.commit_id[:12]} {c.created_at.date()} {c.title}")
    print("файлы и размеры:")
    for s in sorted(info.siblings, key=lambda s: -(s.size or 0))[:5]:
        print(f"  {s.rfilename:<32} {s.size / 1e6:8.1f} МБ")
    print(f"закреплённая ревизия в коде: {BASE_REVISION[:12]} (совпадает с main: {info.sha == BASE_REVISION})")

    print("\n== 2. snapshot_download: только нужные файлы, фиксированный коммит ==")
    from huggingface_hub import snapshot_download
    dry = snapshot_download(BASE_MODEL, revision=BASE_REVISION, dry_run=True)
    total = sum(f.file_size for f in dry) / 1e6
    print(f"весь репозиторий: {len(dry)} файлов, {total:.1f} МБ (dry_run, ничего не скачано)")
    t0 = time.perf_counter()
    path = fetch()
    got = sorted(p.name for p in path.iterdir())
    size = sum(p.stat().st_size for p in path.iterdir()) / 1e6
    print(f"скачано по allow_patterns: {len(got)} файлов, {size:.1f} МБ за {time.perf_counter() - t0:.1f} с")
    print("  ", ", ".join(got))
    print("папка снапшота:", "…/" + "/".join(path.parts[-4:]))
    for r in cache_report():
        print(f"кэш: commit {r['commit'][:12]} refs={r['refs'] or '[]'} {r['size_mb']} МБ")
    print("окружение:", hf_env())

    print("\n== 3. config.json и AutoConfig ==")
    raw = json.loads((path / "config.json").read_text())
    print({k: raw[k] for k in ("architectures", "model_type", "hidden_size", "num_hidden_layers",
                               "num_attention_heads", "intermediate_size", "vocab_size", "max_position_embeddings")})
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(path)
    print(f"AutoConfig → {type(cfg).__name__}; model_type='{cfg.model_type}' выбирает класс в реестре Auto")

    print("\n== 4. safetensors: заголовок без загрузки весов ==")
    s = safetensors_summary(path / "model.safetensors")
    print(f"тензоров {s['tensors']}, параметров {s['params'] / 1e6:.2f} млн, dtypes {s['dtypes']}, "
          f"metadata {s['metadata']}, файл {s['bytes_on_disk'] / 1e6:.1f} МБ")
    for name, dt, shape in s["biggest"]:
        print(f"  {name:<45} {dt} {shape}")
    emb = s["biggest"][0][2]
    print(f"доля эмбеддингов словаря: {emb[0] * emb[1] / s['params']:.0%}")

    print("\n== 5. Auto-классы: одна база — разные головы ==")
    from transformers import AutoModel, AutoModelForMaskedLM, AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    print(f"AutoTokenizer → {type(tok).__name__} (fast={tok.is_fast}), словарь {len(tok)}, "
          f"max_length {tok.model_max_length}")
    enc = tok("Снеговая нагрузка на кровлю в Казани, кН/м²")
    print("токены:", tok.convert_ids_to_tokens(enc["input_ids"]))
    for cls in (AutoModel, AutoModelForMaskedLM, AutoModelForSequenceClassification):
        kw = {"num_labels": 6} if cls is AutoModelForSequenceClassification else {}
        m = cls.from_pretrained(path, **kw)
        n = sum(p.numel() for p in m.parameters())
        print(f"  {cls.__name__:<36} → {type(m).__name__:<32} {n / 1e6:6.2f} млн параметров")

    print("\n== 6. Офлайн-режим: HF_HUB_OFFLINE=1 ==")
    code = ("from transformers import AutoTokenizer; "
            f"t = AutoTokenizer.from_pretrained('{BASE_MODEL}', revision='{BASE_REVISION}'); print('из кэша:', len(t))")
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    print(" ", r.stdout.strip() or r.stderr.strip().splitlines()[-1])
    code2 = "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('cointegrated/rubert-tiny')"
    r = subprocess.run([sys.executable, "-c", code2], env=env, capture_output=True, text=True)
    print("  нет в кэше →", (r.stderr.strip().splitlines() or ["?"])[-1][:150])


if __name__ == "__main__":
    main()
