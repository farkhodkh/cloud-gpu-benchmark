# ch08/lab08_2_ab_test.py
"""Лаба 08.2. A/B двух версий промпта на эталонных случаях (Qwen3-0.6B, жадное декодирование).

1) norms_qa 1.0.0 vs 1.1.0 — 20 вопросов из retrieval_qa.jsonl: есть ли ссылка, проходит ли grounding,
   есть ли в ответе числа эталона;
2) extract_request 1.0.0 vs 1.1.0 (+2 примера по сходству) — 20 запросов: JSON и валидность ProjectRequest.
Результат — сводка и построчный diff (регрессии/улучшения) в runs/ch08/ab.json.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai import GOLDEN_DIR  # noqa: E402
from bimai.chunking import chunk_by_clause  # noqa: E402
from bimai.corpus import load_clauses  # noqa: E402
from bimai.embed import E5Embedder  # noqa: E402
from bimai.llm import HFLocalClient  # noqa: E402
from bimai.prompts import PromptRegistry  # noqa: E402
from bimai.prompts.fewshot import select_examples  # noqa: E402
from bimai.prompts.testing import PromptCase, diff_reports, run_cases, summarize  # noqa: E402
from bimai.llm import extract_json  # noqa: E402
from bimai.rag import REFUSAL, Bm25Retriever, DenseRetriever, HybridRetriever, build_context, numbers_in  # noqa: E402
from bimai.schemas import ProjectRequest  # noqa: E402
from bimai.store import FaissStore  # noqa: E402

OUT = Path("runs/ch08")
OUT.mkdir(parents=True, exist_ok=True)
reg = PromptRegistry(pins={})
chunks = chunk_by_clause(load_clauses())
emb = E5Embedder()
retriever = HybridRetriever([DenseRetriever(emb, FaissStore(emb.dim), chunks), Bm25Retriever(chunks, mode="lemma")])
llm = HFLocalClient()

golden = [json.loads(line) for line in open(GOLDEN_DIR / "retrieval_qa.jsonl", encoding="utf-8")]
qa = [g for g in golden if numbers_in(g["answer"])][1::3][:20]
qa_cases = [PromptCase(g["id"], {"question": g["question"]},
                       ["has_citation", "grounded"] + [f"number:{x:g}" for x in sorted(numbers_in(g["answer"]))][:2])
            for g in qa]


def add_context(v: dict) -> dict:
    v["context"] = build_context(retriever.retrieve(v["question"], 4))
    return v


report = {}
t0 = time.time()
reps = {v: run_cases(llm, reg.get("norms_qa", v), qa_cases, prepare=add_context, max_tokens=200)
        for v in ("1.0.0", "1.1.0")}


def summary_row(rep) -> dict:
    s = summarize(rep)
    contains = [ok for r in rep.results for k, ok in r.passed.items() if k.startswith("number:")]
    refusals = sum(REFUSAL.rstrip(".") in r.output for r in rep.results)
    return {"prompt": s["prompt"], "has_citation": s["has_citation"], "grounded": s["grounded"], "refusals": refusals,
            "numbers_ok": round(sum(contains) / len(contains), 3), "pass_all": s["pass_all"],
            "cases": s["cases"], "latency_s": s["latency_s"]}


print(f"== norms_qa: {len(qa_cases)} вопросов ({time.time() - t0:.0f} с)")
for v, rep in reps.items():
    s = summary_row(rep)
    report[f"norms_qa@{v}"] = s
    print(f"  {s['prompt']:28s} ссылка {s['has_citation']:.2f} | grounding {s['grounded']:.2f} | "
          f"числа эталона {s['numbers_ok']:.2f} | отказов {s['refusals']:2d} | все проверки {s['pass_all']}/{s['cases']} | {s['latency_s']} с/ответ")
d = diff_reports(reps["1.0.0"], reps["1.1.0"])
print(f"  изменения 1.0.0 → 1.1.0: {len(d)} (улучшений {sum('fail → PASS' in x for x in d)}, "
      f"регрессий {sum('регрессия' in x for x in d)})")
for line in [x for x in d if "регрессия" in x][:5] + [x for x in d if "fail → PASS" in x][:5]:
    print("   ", line)
ex = reps["1.0.0"].results[0], reps["1.1.0"].results[0]
print(f"  пример {ex[0].id}:\n    1.0.0: {ex[0].output[:150]!r}\n    1.1.0: {ex[1].output[:150]!r}")

rows = [json.loads(line) for line in open(GOLDEN_DIR / "requests.jsonl", encoding="utf-8")]
pool = [{"text": r["text"], "json": json.dumps(r["gold"], ensure_ascii=False)} for r in rows
        if r["in_scope"] and r["split"] != "dev"]
dev = [r for r in rows if r["in_scope"] and r["split"] == "dev"][:20]
ext_cases = [PromptCase(r["id"], {"text": r["text"], "defaults": {"raw_text": r["text"]}},
                        ["json", "schema:bimai.schemas:ProjectRequest"]) for r in dev]


def add_examples(v: dict) -> dict:
    v["examples"] = select_examples(v["text"], pool, 2, embedder=emb)
    return v


FIELDS = ["building_type", "floors", "length_m", "width_m", "structural_system", "city", "soil"]


def field_accuracy(rep) -> float:
    """Доля верно извлечённых ключевых полей против эталона: «валидный JSON» ещё не значит «верный»."""
    ok = 0
    for r, row in zip(rep.results, dev):
        try:
            d = ProjectRequest.model_validate({"raw_text": row["text"], **extract_json(r.output)}).model_dump(mode="json")
        except Exception:
            continue
        g = row["gold"]
        pred = {**{k: d.get(k) for k in FIELDS[:5]}, "city": d["site"].get("city"), "soil": d["site"].get("soil")}
        gold = {**{k: g.get(k) for k in FIELDS[:5]}, "city": g["site"].get("city"), "soil": g["site"].get("soil")}
        ok += sum(pred[f] == gold[f] for f in FIELDS)
    return ok / (len(FIELDS) * len(dev))


t0 = time.time()
ext = {"1.0.0": run_cases(llm, reg.get("extract_request", "1.0.0"), ext_cases, max_tokens=300),
       "1.1.0": run_cases(llm, reg.get("extract_request", "1.1.0"), ext_cases, prepare=add_examples, max_tokens=300)}
print(f"\n== extract_request: {len(ext_cases)} запросов ({time.time() - t0:.0f} с)")
for v, rep in ext.items():
    s = summarize(rep)
    s["field_acc"] = round(field_accuracy(rep), 3)
    report[f"extract_request@{v}"] = s
    print(f"  {s['prompt']:34s} JSON {s['json']:.2f} | ProjectRequest валиден "
          f"{s['schema:bimai.schemas:ProjectRequest']:.2f} | точность полей {s['field_acc']:.2f} | {s['latency_s']} с/ответ")
for v in ext:
    print(f"  пример ответа {v}: {ext[v].results[0].output[:170]!r}")
(OUT / "ab.json").write_text(json.dumps({"summary": report, "diff_norms_qa": d}, ensure_ascii=False, indent=1),
                             encoding="utf-8")
print(f"сохранено: {OUT / 'ab.json'}")
