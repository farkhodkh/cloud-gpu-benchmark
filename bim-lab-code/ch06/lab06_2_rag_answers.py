# ch06/lab06_2_rag_answers.py
"""Лаба 06.2. Ответы со ссылками: Qwen3-0.6B локально + гибридный поиск + реранкер + проверка обоснованности.

Сравниваем три режима на 16 эталонных вопросах:
  closed-book — модель отвечает без контекста (так «галлюцинации» видны лучше всего);
  RAG         — контекст из норм, ответ со ссылками, одна попытка;
  RAG+fix     — то же, но при непройденной проверке модель получает ошибки и переписывает ответ.
Grounding-проверка (rag.check_grounding) ловит числа, которых нет в процитированных пунктах.
"""
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai import GOLDEN_DIR  # noqa: E402
from bimai.chunking import chunk_by_clause  # noqa: E402
from bimai.corpus import load_clauses  # noqa: E402
from bimai.embed import E5Embedder  # noqa: E402
from bimai.llm import HFLocalClient  # noqa: E402
from bimai.rag import (Bm25Retriever, DenseRetriever, HybridRetriever, RagPipeline, Reranker,  # noqa: E402
                       RerankingRetriever, build_context, check_grounding, numbers_in)
from bimai.store import FaissStore  # noqa: E402

OUT = Path("runs/ch06")
OUT.mkdir(parents=True, exist_ok=True)
N = 16

chunks = chunk_by_clause(load_clauses())
golden = [json.loads(line) for line in open(GOLDEN_DIR / "retrieval_qa.jsonl", encoding="utf-8")]
qs = [g for g in golden if numbers_in(g["answer"])][::4][:N]          # вопросы с числовым ответом, вразброс
emb = E5Embedder()
retriever = RerankingRetriever(HybridRetriever([DenseRetriever(emb, FaissStore(emb.dim), chunks),
                                                Bm25Retriever(chunks, mode="lemma")]), Reranker(), fetch_k=20)
llm = HFLocalClient()                                                  # Qwen/Qwen3-0.6B, MPS/CPU


def correct(answer: str, gold_answer: str) -> bool:
    """Все числа эталонного ответа есть в ответе модели."""
    return numbers_in(gold_answer) <= numbers_in(answer)


rows = []
modes = {"RAG": RagPipeline(retriever, llm, k=4, regenerate=False),
         "RAG+fix": RagPipeline(retriever, llm, k=4, regenerate=True)}
t_start = time.time()
for g in qs:
    hits = retriever.retrieve(g["question"], 4)
    blocks = build_context(hits)
    closed = llm.chat([{"role": "system", "content": "Ты эксперт по строительным нормам РФ. Отвечай кратко, с числами."},
                       {"role": "user", "content": g["question"]}], max_tokens=120).text
    rep = check_grounding(closed, blocks, question=g["question"])
    row = {"id": g["id"], "question": g["question"], "gold": g["answer"],
           "closed": {"text": closed, "grounded": rep.ok, "correct": correct(closed, g["answer"]),
                      "unsupported": rep.unsupported_numbers}}
    for name, pipe in modes.items():
        a = pipe.answer(g["question"], hits=hits)
        row[name] = {"text": a.text, "grounded": a.grounding.ok, "cited": a.grounding.has_citation,
                     "correct": correct(a.text, g["answer"]), "attempts": a.attempts,
                     "unsupported": a.grounding.unsupported_numbers, "reason": a.grounding.reason,
                     "gen_s": round(a.latency_s["generate"], 2)}
    rows.append(row)

print(f"{'режим':12s} {'верно':>6s} {'со ссылкой':>10s} {'прошло проверку':>16s} {'верно среди прошедших':>22s}")
for name in ("closed", "RAG", "RAG+fix"):
    r = [x[name] for x in rows]
    ok = [x for x in r if x["grounded"]]
    cited = sum(x.get("cited", False) for x in r)
    print(f"{name:12s} {sum(x['correct'] for x in r):3d}/{len(r)} {cited:7d}/{len(r)} {len(ok):12d}/{len(r)} "
          f"{sum(x['correct'] for x in ok):16d}/{len(ok)}")
caught = [(x["id"], x["closed"]) for x in rows if not x["closed"]["grounded"] and not x["closed"]["correct"]]
print(f"\nclosed-book: неверных ответов {sum(not x['closed']['correct'] for x in rows)}, "
      f"из них проверка поймала {len(caught)}")
print("\nПримеры (вопрос | эталон | ответ | вердикт проверки):")
for x in rows[:5]:
    print(f"- {x['question']}\n  эталон:      {x['gold']}")
    print(f"  closed-book: {re.sub(chr(10), ' ', x['closed']['text'])[:150]}  → "
          f"{'OK' if x['closed']['grounded'] else 'НЕ ПРОШЁЛ ' + str(x['closed']['unsupported'])}")
    for name in ("RAG", "RAG+fix"):
        y = x[name]
        print(f"  {name:11s}  {re.sub(chr(10), ' ', y['text'])[:150]}  → "
              f"{'OK' if y['grounded'] else 'НЕ ПРОШЁЛ: ' + y['reason']} (попыток {y['attempts']})")
fixed = [x for x in rows if not x["RAG"]["grounded"] and x["RAG+fix"]["grounded"]]
print(f"\nRAG+fix исправил {len(fixed)} ответ(ов), не прошедших проверку с первой попытки")
print(f"среднее время генерации RAG: {sum(x['RAG']['gen_s'] for x in rows) / len(rows):.1f} с; "
      f"всего {time.time() - t_start:.0f} с")
(OUT / "rag_answers.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"сохранено: {OUT / 'rag_answers.json'}")
