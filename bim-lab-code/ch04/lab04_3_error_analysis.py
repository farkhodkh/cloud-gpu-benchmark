# ch04/lab04_3_error_analysis.py
"""Лаба 04.3. Разбор ошибок плотного поиска: какие вопросы проваливаются и почему.

1. e5-small по пунктам: промахи в топ-1 и топ-5, ранг эталона, автоматические метки причин:
   «несколько пунктов», «таблица», «перефраз» (мало общих лемм с эталоном), «число в вопросе».
2. Чувствительность к числам: косинус между запросами, которые отличаются только числом/районом.
3. Тизер гл. 06: BM25 (леммы) + dense через Reciprocal Rank Fusion — сколько промахов закрывает гибрид.

    python ch04/lab04_3_error_analysis.py
"""
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from bimai.chunking import chunk_by_clause  # noqa: E402
from bimai.corpus import load_clauses  # noqa: E402
from bimai.embed import CachedEmbedder, E5Embedder, load_golden, ranking_metrics  # noqa: E402
from ch02.lab02_2_bm25 import BM25, make_tokenizers  # noqa: E402

STOP = {"какой", "какая", "какое", "каков", "сколько", "что", "как", "в", "на", "для", "и", "у", "с", "по", "от",
        "до", "из", "а", "ли", "нужно", "должный", "быть", "принимать", "брать", "минимальный", "минимум", "это"}
PAIRS = [
    ("вес снегового покрова для IV снегового района", "вес снегового покрова для VIII снегового района"),
    ("расчётное сопротивление бетона B25", "расчётное сопротивление бетона B40"),
    ("Sg = 2.0 кПа", "Sg = 4.0 кПа"),
    ("вес снегового покрова для IV снегового района", "минимальная площадь двухкомнатной квартиры"),
]


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion: score(d) = Σ 1/(k + rank). Подробно — гл. 06."""
    score: Counter = Counter()
    for r in rankings:
        for i, d in enumerate(r):
            score[d] += 1 / (k + i + 1)
    return [d for d, _ in score.most_common()]


def main() -> None:
    clauses = load_clauses()
    chunks = chunk_by_clause(clauses)
    keys = [(c.doc_id, c.clause_ids[0]) for c in chunks]
    golden = load_golden()
    gold = [[(g["doc_id"], g["clause_id"]) for g in q["gold"]] for q in golden]
    lem = make_tokenizers()["леммы"]

    emb = CachedEmbedder(E5Embedder(), "runs/cache")
    P = emb.encode([c.text for c in chunks], "passage")
    Q = emb.encode([q["question"] for q in golden], "query")
    dense = [list(np.argsort(-(P @ q))) for q in Q]
    bm = BM25([lem(c.text) for c in chunks])
    sparse = [list(np.argsort(-bm.scores(lem(q["question"])), kind="stable")) for q in golden]
    by_key = {(c.doc_id, c.clause_id): c for c in clauses}

    print("=== Промахи e5-small (пункт + заголовок) ===")
    print(f"{'id':5s} {'ранг':>4s} {'перекр.':>7s}  метки / вопрос / что нашлось первым")
    tags_top1, tags_top5 = Counter(), Counter()
    for qi, q in enumerate(golden):
        gk = set(gold[qi])
        rank = next(i for i, j in enumerate(dense[qi]) if keys[j] in gk) + 1
        if rank == 1:
            continue
        qlem = {w for w in lem(q["question"]) if w not in STOP and not w.isdigit()}
        glem = set(lem(" ".join(by_key[k].text for k in gk)))
        overlap = len(qlem & glem) / max(1, len(qlem))
        tags = []
        if len(gk) > 1:
            tags.append("неск.пунктов")
        if any("|" in by_key[k].text for k in gk):
            tags.append("таблица")
        if overlap < 0.5:
            tags.append("перефраз")
        if re.search(r"\d", q["question"]):
            tags.append("число")
        tags_top1.update(tags)
        if rank > 5:
            tags_top5.update(tags)
        top = keys[dense[qi][0]]
        if rank > 2 or len(gk) == 1 and overlap < 0.5:
            print(f"{q['id']:5s} {rank:4d} {overlap:7.2f}  [{', '.join(tags)}] {q['question']}  "
                  f"→ эталон {sorted(gk)[0][1]}, первым {top[0]} {top[1]}")
    n1 = sum(1 for qi in range(len(golden)) if keys[dense[qi][0]] not in set(gold[qi]))
    print(f"\nпромахов топ-1: {n1} из {len(golden)}; метки: {dict(tags_top1)}")
    print(f"из них вне топ-5: {sum(tags_top5.values()) and dict(tags_top5)}")
    print(f"доля вопросов с таблицей в эталоне по всему набору: "
          f"{sum(any('|' in by_key[k].text for k in g) for g in gold) / len(gold):.0%}")

    print("\n=== Чувствительность к числам (косинус e5-small, query:) ===")
    for a, b in PAIRS:
        va, vb = emb.encode([a, b], "query")
        print(f"  {float(va @ vb):.3f}  «{a}» ↔ «{b}»")

    print("\n=== Тизер гл. 06: гибрид BM25 + dense (RRF, k=60) ===")
    hybrid = [rrf([d[:50], s[:50]]) for d, s in zip(dense, sparse)]
    print(f"{'метод':14s}  R@1    R@5    MRR")
    for name, runs in (("dense e5", dense), ("BM25 леммы", sparse), ("RRF гибрид", hybrid)):
        m = ranking_metrics([[keys[j] for j in r[:10]] for r in runs], gold, ks=(1, 5))
        print(f"{name:14s} {m['recall@1']:.3f}  {m['recall@5']:.3f}  {m['mrr']:.3f}")


if __name__ == "__main__":
    main()
