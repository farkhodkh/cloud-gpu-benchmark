# ch07/lab07_2_structured.py
"""Лаба 07.2. Structured output: текст → ProjectRequest и пункт нормы → Requirement на Qwen3-0.6B.

Три способа на 20 запросах из data/golden/requests.jsonl:
  A. схема в промпте, без ремонта (retries=0);
  B. схема в промпте + повтор с текстом ошибки (retries=1);
  C. constrained decoding (xgrammar): грамматика JSON Schema запрещает «неправильные» токены.
Метрики: доля разбираемого JSON, доля прошедших pydantic, точность ключевых полей против эталона.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai import GOLDEN_DIR  # noqa: E402
from bimai.corpus import load_clauses  # noqa: E402
from bimai.llm import HFLocalClient, structured  # noqa: E402
from bimai.prompts import get_registry  # noqa: E402
from bimai.schemas import ProjectRequest, Requirement  # noqa: E402

OUT = Path("runs/ch07")
OUT.mkdir(parents=True, exist_ok=True)
rows = [json.loads(line) for line in open(GOLDEN_DIR / "requests.jsonl", encoding="utf-8")]
rows = [r for r in rows if r["in_scope"]][:20]
FIELDS = ["building_type", "floors", "length_m", "width_m", "structural_system", "city", "soil"]


def flat(d: dict) -> dict:
    site = d.get("site") or {}
    return {**{k: d.get(k) for k in FIELDS[:5]}, "city": site.get("city"), "soil": site.get("soil")}


def same(a, b) -> bool:
    if isinstance(b, float) or isinstance(a, float):
        return a is not None and b is not None and abs(float(a) - float(b)) < 1e-6
    return a == b


llm = HFLocalClient(constrained=True)        # constrained включается только при native=True (schema в chat)
prompt = get_registry().get("extract_request", "1.1.0")
modes = {"A: схема в промпте": dict(retries=0), "B: + ремонт": dict(retries=1),
         "C: xgrammar": dict(retries=0, native=True)}
summary = {}
for name, kw in modes.items():
    t0 = time.time()
    js = sv = ok = 0
    correct = total = 0
    examples = []
    for r in rows:
        msgs = prompt.render(text=r["text"]).messages
        res = structured(llm, msgs, ProjectRequest, defaults={"raw_text": r["text"]}, max_tokens=300, **kw)
        js += res.valid_json_first
        sv += res.valid_schema_first
        ok += res.value is not None
        if res.value is not None:
            pred, gold = flat(res.value.model_dump(mode="json")), flat(r["gold"])
            correct += sum(same(pred[f], gold[f]) for f in FIELDS)
        total += len(FIELDS)
        if res.value is None and len(examples) < 2:
            examples.append((r["text"], res.errors[-1][:160] if res.errors else res.raw[-1][:160]))
    summary[name] = {"json_valid_first": js / len(rows), "schema_valid_first": sv / len(rows),
                     "valid_final": ok / len(rows), "field_acc": correct / total, "sec": time.time() - t0}
    s = summary[name]
    print(f"{name:20s} JSON с 1-й попытки {s['json_valid_first']:.2f} | схема с 1-й {s['schema_valid_first']:.2f} | "
          f"валидно в итоге {s['valid_final']:.2f} | точность полей {s['field_acc']:.2f} | {s['sec']:.0f} с")
    for text, err in examples:
        print(f"     ✗ {text[:50]!r}: {err}")

print("\n== Requirement из текста пункта (6 пунктов, схема в промпте + ремонт / xgrammar)")
by_id = {(c.doc_id, c.clause_id): c for c in load_clauses()}
picks = [("UN-02", "6.4", 1.4), ("UN-02", "7.3", 1.4), ("UN-01", "5.2", 2.8), ("UN-04", "5.1", 0.16),
         ("UN-06", "4.3", 1.9), ("UN-01", "6.4", 1.05)]
for native in (False, True):
    good = 0
    for doc, cl, val in picks:
        c = by_id[(doc, cl)]
        msgs = [{"role": "system", "content": "Выпиши требование пункта нормы как JSON Requirement. value — число из "
                                              "текста, citations — [{doc_id, clause_id}]."},
                {"role": "user", "content": f"{doc} п. {cl}: {c.text}"}]
        res = structured(llm, msgs, Requirement, retries=0 if native else 1, native=native, max_tokens=250)
        v = res.value
        good += bool(v and v.value is not None and abs(v.value - val) < 1e-9 and v.citations
                     and v.citations[0].clause_id == cl)
    print(f"  {'xgrammar' if native else 'промпт+ремонт':14s}: верное value и ссылка в {good}/{len(picks)}")
(OUT / "structured.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
