# ch04/lab04_2_models.py
"""Лаба 04.2. Сравнение эмбеддеров на корпусе норм: качество, скорость, размерность.

Модели: multilingual-e5-small (118M), paraphrase-multilingual-MiniLM-L12-v2 (118M),
Qwen3-Embedding-0.6B (596M, инструкция для запроса), deepvk/USER-bge-m3 (359M, русскоязычная доводка bge-m3).
Отдельно — что будет без префиксов/инструкций. Фрагменты — пункты с заголовком (chunk_by_clause).

    python ch04/lab04_2_models.py
Первый запуск скачивает ~2.5 ГБ (Qwen3-Embedding-0.6B и USER-bge-m3).
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from bimai.chunking import chunk_by_clause  # noqa: E402
from bimai.corpus import load_clauses  # noqa: E402
from bimai.embed import PRESETS, STEmbedder, load_golden, ranking_metrics  # noqa: E402

RUNS = [  # (подпись, модель, префикс запроса, префикс фрагмента)
    ("e5-small", *(lambda p: (p.model_name, p.query_prefix, p.passage_prefix))(PRESETS["e5-small"])),
    ("e5-small без префиксов", PRESETS["e5-small"].model_name, "", ""),
    ("MiniLM-L12 multi", PRESETS["minilm-multi"].model_name, "", ""),
    ("Qwen3-Emb-0.6B", PRESETS["qwen3-emb-0.6b"].model_name, PRESETS["qwen3-emb-0.6b"].query_prefix, ""),
    ("Qwen3-Emb-0.6B без инстр.", PRESETS["qwen3-emb-0.6b"].model_name, "", ""),
    ("USER-bge-m3", PRESETS["user-bge-m3"].model_name, "", ""),
]


def main() -> None:
    chunks = chunk_by_clause(load_clauses())
    texts = [c.text for c in chunks]
    keys = [(c.doc_id, c.clause_ids[0]) for c in chunks]
    golden = load_golden()
    gold = [[(g["doc_id"], g["clause_id"]) for g in q["gold"]] for q in golden]
    questions = [q["question"] for q in golden]

    print(f"{'модель':26s} {'dim':>5s} {'max_len':>7s} {'загр,с':>6s} {'фрагм/с':>8s} {'R@1':>6s} {'R@5':>6s} {'MRR':>6s}")
    results = {}
    for name, model, qp, pp in RUNS:
        t0 = time.perf_counter()
        emb = STEmbedder(model, qp, pp, max_seq_length=512 if "MiniLM" not in name else 128)
        t_load = time.perf_counter() - t0
        emb.encode(texts, "passage")                                # прогрев: MPS/CUDA компилируют ядра под формы батчей
        t0 = time.perf_counter()
        P = emb.encode(texts, "passage")
        speed = len(texts) / (time.perf_counter() - t0)
        Q = emb.encode(questions, "query")
        order = np.argsort(-(Q @ P.T), axis=1)[:, :10]
        ranked = [[keys[j] for j in row] for row in order]
        m = ranking_metrics(ranked, gold, ks=(1, 5))
        results[name] = {"model": model, "dim": emb.dim, "passages_per_s": speed, **m}
        print(f"{name:26s} {emb.dim:5d} {emb.model.max_seq_length:7d} {t_load:6.1f} {speed:8.1f} "
              f"{m['recall@1']:6.3f} {m['recall@5']:6.3f} {m['mrr']:6.3f}")
        del emb
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    (Path("runs/ch04") / "models.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    Path("runs/ch04").mkdir(parents=True, exist_ok=True)
    main()
