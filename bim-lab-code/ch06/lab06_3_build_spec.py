# ch06/lab06_3_build_spec.py
"""Лаба 06.3. ProjectRequest → ProjectSpec: темы → поиск по нормам → требования со ссылками.

Запрос: «Жилой дом 9 этажей в Казани, 36×14 м, монолитный каркас, суглинок».
Режим auto: Qwen3-0.6B предлагает требования, программа проверяет ссылку и число; что не прошло —
заменяется детерминированным извлечением из найденных пунктов (fallback). Результат — runs/ch06/spec.json.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.chunking import chunk_by_clause  # noqa: E402
from bimai.corpus import load_clauses  # noqa: E402
from bimai.embed import E5Embedder  # noqa: E402
from bimai.llm import HFLocalClient  # noqa: E402
from bimai.rag import Bm25Retriever, DenseRetriever, HybridRetriever, SpecTrace, build_spec  # noqa: E402
from bimai.schemas import BuildingType, ProjectRequest, Site, StructuralSystem  # noqa: E402
from bimai.store import FaissStore  # noqa: E402

OUT = Path("runs/ch06")
OUT.mkdir(parents=True, exist_ok=True)
TEXT = "Жилой дом 9 этажей в Казани, 36×14 м, монолитный каркас, суглинок"

try:                                         # разбор текста — глава 09 (правила, без LLM)
    from bimai.nlp.parser import parse_request
    request = parse_request(TEXT).request
    print("ProjectRequest из bimai.nlp.parser (гл. 09)")
except (ImportError, AttributeError):
    request = ProjectRequest(raw_text=TEXT, building_type=BuildingType.residential, floors=9, length_m=36,
                             width_m=14, structural_system=StructuralSystem.monolithic_frame,
                             site=Site(city="Казань", soil="loam"))
    print("ProjectRequest собран вручную (модуль гл. 09 недоступен)")
print(request.model_dump_json(exclude_none=True))

chunks = chunk_by_clause(load_clauses())
emb = E5Embedder()
retriever = HybridRetriever([DenseRetriever(emb, FaissStore(emb.dim), chunks), Bm25Retriever(chunks, mode="lemma")])

t0 = time.time()
det = build_spec(request, None, retriever, mode="fallback")
print(f"\nfallback (без LLM): {len(det.requirements)} требований за {time.time() - t0:.1f} с")

llm = HFLocalClient()
trace = SpecTrace()
t0 = time.time()
spec = build_spec(request, llm, retriever, mode="auto", trace=trace)
print(f"auto (Qwen3-0.6B + проверка + fallback): {len(spec.requirements)} требований за {time.time() - t0:.0f} с\n")
print(f"{'тема':22s} {'пунктов':>7s} {'LLM дала':>8s} {'принято':>7s}  источник")
for r in trace.rows:
    print(f"{r['topic']:22s} {r['hits']:7d} {r['llm']:8d} {r['accepted']:7d}  {r['source']}")
rej = [(r["topic"], w) for r in trace.rows for w in r["rejected"]]
print(f"\nОтклонено требований LLM: {len(rej)}. Примеры причин:")
for t, w in rej[:6]:
    print(f"  [{t}] {w}")

print("\nИтоговые требования:")
for r in spec.requirements:
    cits = ", ".join(f"{c.doc_id} п. {c.clause_id}" for c in r.citations)
    val = f"{r.value:g} {r.unit or ''}".strip() if r.value is not None else "—"
    print(f"  {r.topic:18s} {val:>16s}  {r.statement[:70]}  [{cits}]")
print("\nРазделы документации:", ", ".join(s.code for s in spec.sections))
print("Допущения:", *spec.assumptions, sep="\n  ")
print("Открытые вопросы:", *spec.open_questions, sep="\n  ")
key = {(r.topic, r.value) for r in det.requirements if r.value is not None}
mine = {(r.topic, r.value) for r in spec.requirements if r.value is not None}
print(f"\nчисловых требований: fallback {len(key)}, auto {len(mine)}, совпадают {len(key & mine)}")
(OUT / "spec.json").write_text(spec.model_dump_json(indent=1), encoding="utf-8")
(OUT / "spec_fallback.json").write_text(det.model_dump_json(indent=1), encoding="utf-8")
print(f"сохранено: {OUT / 'spec.json'} ({(OUT / 'spec.json').stat().st_size // 1024} КБ)")
