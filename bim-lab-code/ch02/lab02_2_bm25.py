# ch02/lab02_2_bm25.py
"""Лаба 02.2. BM25 с нуля на numpy, сверка с rank_bm25 и recall@5 на 80 эталонных вопросах.

Документ = пункт нормы (с заголовком документа и раздела, как в bimai.chunking.chunk_by_clause).
Сравниваем три способа нормализации слов: как есть (нижний регистр), стемминг Snowball, лемматизация pymorphy3.

    python ch02/lab02_2_bm25.py
"""
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402

from bimai.chunking import chunk_by_clause  # noqa: E402
from bimai.corpus import load_clauses  # noqa: E402
from bimai.embed import load_golden, ranking_metrics  # noqa: E402

WORD = re.compile(r"[а-яёa-z0-9]+(?:[.,][0-9]+)?", re.I)   # слово или число с дробной частью: 1.5, 0.30


class BM25:
    """Okapi BM25 в матричном виде: матрица tf (документы × термины) и вектор idf.

    score(q, d) = Σ_t∈q idf(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 − b + b·|d|/avgdl))
    idf(t) = ln((N − n_t + 0.5) / (n_t + 0.5)); отрицательные idf (термин в > половине документов)
    заменяются на ε·среднее(idf) — ровно как в rank_bm25, чтобы результаты совпали."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75, eps: float = 0.25):
        self.vocab = {t: i for i, t in enumerate(sorted({t for d in docs for t in d}))}
        self.tf = np.zeros((len(docs), len(self.vocab)), dtype=np.float64)
        for i, d in enumerate(docs):
            for t in d:
                self.tf[i, self.vocab[t]] += 1
        n_docs = len(docs)
        df = (self.tf > 0).sum(0)
        idf = np.log(n_docs - df + 0.5) - np.log(df + 0.5)
        idf[idf < 0] = eps * idf.mean()
        self.idf = idf
        dl = self.tf.sum(1)
        norm = k1 * (1 - b + b * dl / dl.mean())                         # знаменатель зависит от длины документа
        self.weights = self.tf * (k1 + 1) / (self.tf + norm[:, None])    # насыщение tf: 1, 2, 10 вхождений ≠ ×10
        self.weights *= self.idf[None, :]

    def scores(self, query: list[str]) -> np.ndarray:
        cols = [self.vocab[t] for t in query if t in self.vocab]           # повтор слова в запросе считается дважды
        return self.weights[:, cols].sum(1) if cols else np.zeros(len(self.weights))


def make_tokenizers():
    import pymorphy3
    import snowballstemmer

    stem = snowballstemmer.stemmer("russian")
    morph = pymorphy3.MorphAnalyzer()
    cache: dict[str, str] = {}

    def lemma(w: str) -> str:
        if w not in cache:
            cache[w] = morph.parse(w)[0].normal_form
        return cache[w]

    words = lambda s: WORD.findall(s.lower().replace("ё", "е"))  # noqa: E731
    return {
        "слова": words,
        "стемминг": lambda s: stem.stemWords(words(s)),
        "леммы": lambda s: [lemma(w) for w in words(s)],
    }


def main() -> None:
    chunks = chunk_by_clause(load_clauses())
    golden = load_golden()
    gold = [[(g["doc_id"], g["clause_id"]) for g in q["gold"]] for q in golden]
    keys = [(c.doc_id, c.clause_ids[0]) for c in chunks]
    print(f"документов (пунктов): {len(chunks)}, вопросов: {len(golden)}")

    toks = make_tokenizers()
    print("\nпример:", golden[18]["question"])
    for name, f in toks.items():
        print(f"  {name:9s} {f(golden[18]['question'])}")

    results = {}
    for name, f in toks.items():
        docs = [f(c.text) for c in chunks]
        t0 = time.perf_counter()
        ours = BM25(docs)
        t_ours = time.perf_counter() - t0
        ref = BM25Okapi(docs)
        max_diff, ranked = 0.0, []
        for q in golden:
            qt = f(q["question"])
            s = ours.scores(qt)
            max_diff = max(max_diff, float(np.abs(s - ref.get_scores(qt)).max()))
            ranked.append([keys[i] for i in np.argsort(-s, kind="stable")[:10]])
        m = ranking_metrics(ranked, gold, ks=(1, 5, 10))
        results[name] = m
        print(f"\n[{name}] словарь {len(ours.vocab)} терминов, индекс {t_ours * 1000:.0f} мс, "
              f"макс. |наш − rank_bm25| = {max_diff:.2e}")
        print(f"  recall@1 {m['recall@1']:.3f}  recall@5 {m['recall@5']:.3f}  recall@10 {m['recall@10']:.3f}  "
              f"hit@5 {m['hit@5']:.3f}  MRR {m['mrr']:.3f}")

    # Что BM25 НЕ находит даже с леммами — материал для сравнения с плотным поиском (лаба 02.3)
    f = toks["леммы"]
    bm = BM25([f(c.text) for c in chunks])
    print("\nпромахи BM25 (леммы) в топ-5:")
    misses = 0
    for q, g in zip(golden, gold):
        top = [keys[i] for i in np.argsort(-bm.scores(f(q["question"])), kind="stable")[:5]]
        if not set(g) & set(top):
            misses += 1
            if misses <= 8:
                print(f"  {q['id']} {q['question'][:70]:70s} эталон {g[0][0]} {g[0][1]}, топ-1 {top[0][0]} {top[0][1]}")
    print(f"  всего промахов: {misses} из {len(golden)}")
    out = Path("runs/ch02")
    out.mkdir(parents=True, exist_ok=True)
    (out / "bm25_metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
