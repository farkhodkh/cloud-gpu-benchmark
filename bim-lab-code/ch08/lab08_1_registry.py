# ch08/lab08_1_registry.py
"""Лаба 08.1. Реестр промптов: версии, закрепление, рендер, хеш, few-shot по сходству, стабильный префикс."""
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transformers import AutoTokenizer  # noqa: E402

from bimai import GOLDEN_DIR  # noqa: E402
from bimai.chunking import chunk_by_clause  # noqa: E402
from bimai.corpus import load_clauses  # noqa: E402
from bimai.embed import E5Embedder  # noqa: E402
from bimai.prompts import PromptRegistry, get_registry  # noqa: E402
from bimai.prompts.fewshot import select_examples  # noqa: E402
from bimai.prompts.registry import TEMPLATES_DIR  # noqa: E402
from bimai.rag import Bm25Retriever, build_context  # noqa: E402

reg = get_registry()
print("== Реестр (prompts.lock.yaml закрепляет версии):")
for r in reg.table():
    print(f"  {r['id']:16s} {r['version']:6s} #{r['hash']} {'[pinned]' if r['pinned'] else '        '} {r['changelog'][:70]}")

bm25 = Bm25Retriever(chunk_by_clause(load_clauses()), mode="lemma")
q = "Какой вес снегового покрова для IV района?"
ctx = build_context(bm25.retrieve(q, 2))
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
print("\n== Рендер одной и той же задачи двумя версиями norms_qa")
for v in ("1.0.0", "1.1.0"):
    r = reg.render("norms_qa", v, question=q, context=ctx)
    n = [len(tok.encode(m["content"])) for m in r.messages]
    print(f"--- {r.ref}: system {n[0]} ток., user {n[1]} ток.; params={r.params}")
    print("    " + r.messages[1]["content"][:260].replace("\n", "\n    "))

print("\n== Закрепление версии: код просит «norms_qa», а получает то, что в lock-файле")
print(f"  lock-файл:            get('norms_qa') → {reg.get('norms_qa').version}")
print(f"  без lock (последняя): get('norms_qa') → {PromptRegistry(pins={}).get('norms_qa').version}")
print(f"  откат закреплением:   get('norms_qa') → {PromptRegistry(pins={'norms_qa': '1.0.0'}).get('norms_qa').version}"
      "  (правка одной строки в prompts.lock.yaml, код не меняется)")

print("\n== StrictUndefined: забытая переменная — ошибка, а не пустое место в промпте")
try:
    reg.render("norms_qa", "1.1.0", question=q)
except Exception as e:                       # jinja2.exceptions.UndefinedError
    print(f"  {type(e).__name__}: {e}")

print("\n== Хеш ловит любую правку файла (меняем один символ в копии реестра)")
tmp = Path(tempfile.mkdtemp()) / "templates"
shutil.copytree(TEMPLATES_DIR, tmp)
f = tmp / "norms_qa" / "1.1.0.j2"
f.write_text(f.read_text(encoding="utf-8").replace("1–3 коротких", "1–2 коротких"), encoding="utf-8")
print(f"  было #{reg.get('norms_qa', '1.1.0').hash}, стало #{PromptRegistry(tmp, pins={}).get('norms_qa', '1.1.0').hash}"
      " — версию нужно поднять до 1.1.1, иначе логи врут о том, каким промптом получен ответ")

print("\n== Few-shot: статические примеры vs ближайшие по смыслу (E5)")
rows = [json.loads(line) for line in open(GOLDEN_DIR / "requests.jsonl", encoding="utf-8")]
pool = [{"text": r["text"], "json": json.dumps(r["gold"], ensure_ascii=False)} for r in rows
        if r["in_scope"] and r["split"] != "dev"]
query = "Школа на 3 этажа в Краснодаре, кирпичные стены, грунт песок, 60 на 18"
emb = E5Embedder()
print(f"  запрос: {query}\n  пул примеров: {len(pool)}")
print("  статические (первые 2):", [p["text"][:45] for p in pool[:2]])
print("  по сходству (E5):      ", [p["text"][:45] for p in select_examples(query, pool, 2, embedder=emb)])
print("  по сходству (токены):  ", [p["text"][:45] for p in select_examples(query, pool, 2)])
r = reg.render("extract_request", "1.1.0", text=query, examples=select_examples(query, pool, 2, embedder=emb))
print(f"  system с примерами: {len(tok.encode(r.messages[0]['content']))} токенов")

print("\n== Стабильный префикс (дружелюбность к кэшу промптов)")
q2 = "Какой коэффициент надёжности для бетонных конструкций?"
for v in ("1.0.0", "1.1.0"):
    a = reg.render("norms_qa", v, question=q, context=ctx).messages
    b = reg.render("norms_qa", v, question=q2, context=build_context(bm25.retrieve(q2, 2))).messages
    same_sys = a[0]["content"] == b[0]["content"]
    prefix = len(tok.encode(a[0]["content"])) if same_sys else 0
    print(f"  norms_qa {v}: system одинаковый для разных вопросов: {same_sys}; кэшируемый префикс ≈ {prefix} ток.")
