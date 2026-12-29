# ch04/lab04_1_chunking.py
"""Лаба 04.1. Стратегии чанкинга на 80 эталонных вопросах (эмбеддер multilingual-e5-small).

Для каждой стратегии: число фрагментов, длина в токенах e5, recall@1/@5, MRR, nDCG@5 и сколько токенов
контекста получит LLM из топ-5. k считается во фрагментах: 5 фрагментов = 5 кусков в промпте.

    python ch04/lab04_1_chunking.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from bimai.chunking import (chunk_by_clause, chunk_fixed, chunk_parent_child, chunk_recursive,  # noqa: E402
                            chunk_semantic, hf_token_spans)
from bimai.corpus import load_clauses  # noqa: E402
from bimai.embed import CachedEmbedder, E5Embedder, load_golden, ranking_metrics  # noqa: E402

MODEL = "intfloat/multilingual-e5-small"
BUDGET = 512          # бюджет контекста в токенах: честное сравнение мелких и крупных фрагментов


def recall_at_budget(items, gold_keys, ntok) -> float:
    """Берём фрагменты по порядку, пока помещаются в BUDGET токенов (первый — всегда), считаем покрытие эталона."""
    used, covered = 0, set()
    for i, c in enumerate(items):
        t = ntok(c.text)
        if i and used + t > BUDGET:
            break
        used += t
        covered |= {(c.doc_id, cid) for cid in c.clause_ids} & set(gold_keys)
    return len(covered) / len(gold_keys)


def main() -> None:
    clauses = load_clauses()
    golden = load_golden()
    gold = [[(g["doc_id"], g["clause_id"]) for g in q["gold"]] for q in golden]
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.model_max_length = 10**6                       # считаем длину, а не кормим модель: без предупреждений
    spans = hf_token_spans(tok)
    ntok = lambda s: len(spans(s))  # noqa: E731
    emb = CachedEmbedder(E5Embedder(MODEL), "runs/cache")
    Q = emb.encode([q["question"] for q in golden], "query")

    children, parents = chunk_parent_child(clauses, child_tokens=48, token_spans=spans)
    strategies = {
        "пункт + заголовок": chunk_by_clause(clauses),
        "пункт без заголовка": chunk_by_clause(clauses, with_header=False),
        "fixed 128/32": chunk_fixed(clauses, 128, 32, spans),
        "fixed 128/32 + загол.": chunk_fixed(clauses, 128, 32, spans, contextual=True),
        "fixed 64/16 + загол.": chunk_fixed(clauses, 64, 16, spans, contextual=True),
        "recursive 200": chunk_recursive(clauses, 200, spans),
        "recursive 200 + загол.": chunk_recursive(clauses, 200, spans, contextual=True),
        "parent-child 48→пункт": children,
        "semantic 0.80": chunk_semantic(clauses, emb.inner, threshold=0.80),
        "semantic 0.86": chunk_semantic(clauses, emb.inner, threshold=0.86),
    }
    print(f"{'стратегия':24s} {'фрагм.':>6s} {'ток.ср':>6s} {'макс':>5s} {'R@1':>6s} {'R@5':>6s} "
          f"{'MRR':>6s} {'nDCG@5':>6s} {'ток.топ5':>8s} {'п/фр':>5s} {'R@512т':>7s}")
    results = {}
    for name, chunks in strategies.items():
        t0 = time.perf_counter()
        P = emb.encode([c.text for c in chunks], "passage")
        order = np.argsort(-(Q @ P.T), axis=1)
        ranked, ctx, rb = [], [], []
        for qi in range(len(golden)):
            if name.startswith("parent-child"):            # дети → родители, без повторов
                seen, items = set(), []
                for j in order[qi]:
                    pid = chunks[j].meta["parent_id"]
                    if pid not in seen:
                        seen.add(pid)
                        items.append(parents[pid])
                    if len(items) == 10:
                        break
            else:
                items = [chunks[j] for j in order[qi][:10]]
            ranked.append([[(c.doc_id, cid) for cid in c.clause_ids] for c in items])
            ctx.append(sum(ntok(c.text) for c in items[:5]))
            rb.append(recall_at_budget(items, gold[qi], ntok))
        m = ranking_metrics(ranked, gold, ks=(1, 5))
        lens = [ntok(c.text) for c in chunks]
        cpc = np.mean([len(c.clause_ids) for c in chunks])
        results[name] = {**m, "chunks": len(chunks), "mean_tokens": float(np.mean(lens)), "ctx_top5": float(np.mean(ctx)),
                         "recall_budget": float(np.mean(rb)), "clauses_per_chunk": float(cpc)}
        print(f"{name:24s} {len(chunks):6d} {np.mean(lens):6.0f} {max(lens):5d} {m['recall@1']:6.3f} "
              f"{m['recall@5']:6.3f} {m['mrr']:6.3f} {m['ndcg@5']:6.3f} {np.mean(ctx):8.0f} {cpc:5.1f} "
              f"{np.mean(rb):7.3f}   ({time.perf_counter() - t0:.1f} с)")
    print(f"\nкэш эмбеддингов: попаданий {emb.hits}, вычислений {emb.misses} (runs/cache)")
    over = sum(1 for c in strategies["fixed 128/32"] if len(c.clause_ids) > 1)
    print(f"fixed 128/32: {over} из {len(strategies['fixed 128/32'])} фрагментов режут 2+ пункта")
    ex = strategies["fixed 128/32"][3]
    print(f"пример fixed-фрагмента ({ex.clause_ids}): …{ex.text[:150]!r}…")
    out = Path("runs/ch04")
    out.mkdir(parents=True, exist_ok=True)
    (out / "chunking.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
