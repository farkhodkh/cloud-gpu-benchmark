# ch02/lab02_3_attention_dense.py
"""Лаба 02.3. Внимание внутри энкодера и плотный поиск против BM25.

Часть 1. Берём multilingual-e5-small (энкодер XLM-R, 12 слоёв × 12 голов), подаём пункт нормы и печатаем
текстовую тепловую карту: сколько внимания каждый токен отдаёт числу «2.0» на разных слоях.
Часть 2. Плотный поиск e5-small против BM25 с леммами на 80 эталонных вопросах: recall@5 и где кто выигрывает.

    python ch02/lab02_3_attention_dense.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

from bimai.chunking import chunk_by_clause  # noqa: E402
from bimai.corpus import load_clauses  # noqa: E402
from bimai.embed import CachedEmbedder, E5Embedder, load_golden, ranking_metrics  # noqa: E402
from ch02.lab02_2_bm25 import BM25, make_tokenizers  # noqa: E402

MODEL = "intfloat/multilingual-e5-small"
TEXT = "passage: Нормативный вес снегового покрова для IV снегового района принимается равным 2.0 кПа."
LAYERS = (1, 4, 8, 12)
BAR = " ▁▂▃▄▅▆▇█"


def bar(x: float, vmax: float) -> str:
    return BAR[min(len(BAR) - 1, int(x / vmax * (len(BAR) - 1) + 0.5))]


def attention_part() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL, attn_implementation="eager").eval()   # eager — чтобы вернуть веса внимания
    enc = tok(TEXT, return_tensors="pt")
    with torch.no_grad():
        out = model(**enc, output_attentions=True)
    att = torch.stack(out.attentions)[:, 0]          # (слои, головы, запрос, ключ)
    pieces = tok.convert_ids_to_tokens(enc["input_ids"][0])
    num = [i for i, p in enumerate(pieces) if "2.0" in p]
    print(f"токены ({len(pieces)}): {pieces}")
    print(f"число «2.0» — позиция {num}; веса усреднены по 12 головам\n")
    print(f"{'токен':14s} " + " ".join(f"L{l:<2d}" for l in LAYERS) + "   доля внимания к «2.0» (слой 12)")
    to_num = att[:, :, :, num].sum(-1).mean(1)        # (слои, запрос): сколько внимания запрос отдаёт числу
    vmax = float(to_num[[l - 1 for l in LAYERS]].max())
    for i, p in enumerate(pieces):
        cells = "  ".join(f" {bar(float(to_num[l - 1, i]), vmax)}" for l in LAYERS)
        print(f"{p:14s} {cells}    {float(to_num[11, i]):.3f}")
    # Кого «слушает» само число на последнем слое
    row = att[11, :, num[0]].mean(0)
    top = torch.topk(row, 5)
    print("\nчисло «2.0» на слое 12 смотрит на:",
          ", ".join(f"{pieces[j]} {v:.2f}" for v, j in zip(top.values.tolist(), top.indices.tolist())))
    head_max = att[11, :, :, num[0]].max(-1)
    h = int(head_max.values.argmax())
    print(f"самая «числовая» голова слоя 12: №{h}, её максимум внимания к числу от токена "
          f"«{pieces[int(head_max.indices[h])]}» = {float(head_max.values[h]):.2f}")


def retrieval_part() -> None:
    chunks = chunk_by_clause(load_clauses())
    keys = [(c.doc_id, c.clause_ids[0]) for c in chunks]
    golden = load_golden()
    gold = [[(g["doc_id"], g["clause_id"]) for g in q["gold"]] for q in golden]

    emb = CachedEmbedder(E5Embedder(MODEL), "runs/cache")
    P = emb.encode([c.text for c in chunks], "passage")
    Q = emb.encode([q["question"] for q in golden], "query")
    dense = [[keys[i] for i in np.argsort(-(P @ q))[:10]] for q in Q]     # косинус = скалярное произведение

    f = make_tokenizers()["леммы"]
    bm = BM25([f(c.text) for c in chunks])
    sparse = [[keys[i] for i in np.argsort(-bm.scores(f(q["question"])), kind="stable")[:10]] for q in golden]

    print(f"\n{'метод':16s} recall@1  recall@5  hit@5   MRR")
    for name, ranked in (("BM25 (леммы)", sparse), ("e5-small dense", dense)):
        m = ranking_metrics(ranked, gold, ks=(1, 5))
        print(f"{name:16s} {m['recall@1']:.3f}     {m['recall@5']:.3f}     {m['hit@5']:.3f}  {m['mrr']:.3f}")

    hit = lambda r, g: bool(set(r[:5]) & set(g))  # noqa: E731
    only_d = [i for i in range(len(golden)) if hit(dense[i], gold[i]) and not hit(sparse[i], gold[i])]
    only_s = [i for i in range(len(golden)) if hit(sparse[i], gold[i]) and not hit(dense[i], gold[i])]
    both = [i for i in range(len(golden)) if not hit(sparse[i], gold[i]) and not hit(dense[i], gold[i])]
    print(f"\nнашёл только dense ({len(only_d)}):")
    for i in only_d:
        print(f"  {golden[i]['id']} {golden[i]['question']}")
    print(f"нашёл только BM25 ({len(only_s)}):")
    for i in only_s:
        print(f"  {golden[i]['id']} {golden[i]['question']}")
    print(f"не нашёл никто ({len(both)}):", ", ".join(golden[i]["id"] for i in both) or "—")


if __name__ == "__main__":
    attention_part()
    retrieval_part()
