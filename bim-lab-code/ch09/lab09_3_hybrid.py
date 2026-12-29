# ch09/lab09_3_hybrid.py
"""Лаб 09.3. Гибридный парсер: правила + LLM для пробелов + проверки + Site + уточняющие вопросы.
Сравнение трёх подходов на holdout (числа LLM берутся из результатов лабы 09.2)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import time

from bimai.infer.hf_local import HFLocalLLM
from bimai.nlp.metrics import format_report, load_requests, score
from bimai.nlp.parser import parse_request
from bimai.nlp.rules import extract_rules

OUT = Path("runs/ch09")
OUT.mkdir(parents=True, exist_ok=True)
llm = HFLocalLLM()

# 1. Три запроса целиком: что получил агент и что спросим у пользователя
for text in ["Жилой дом 9 этажей в Казани, 36×14 м, монолитный каркас, суглинок",
             "Админестративное здание в 4 этажа, 30 на 15, кирпичные несущие стены, Новосибирск",
             "Офисное здание в Туле, 4 этажа, площадь 5000 м2, 30x20",
             "Напиши стихотворение про бетон"]:
    r = parse_request(text, llm)
    print(f"\n>>> {text}")
    if not r.in_scope:
        print("  вне темы:", r.questions[0])
        continue
    print("  request:", r.request.model_dump(mode="json", exclude={"raw_text"}, exclude_none=True))
    print("  источники:", r.sources)
    for name in ("warnings", "notes", "conflicts", "assumptions", "questions"):
        for x in getattr(r, name):
            print(f"  {name[:-1]}: {x}")

# 2. Метрики гибрида
results = {}
for split in ("dev", "holdout"):
    rows = load_requests(split)
    t0 = time.perf_counter()
    parsed = [parse_request(x["text"], llm) for x in rows]
    sec = (time.perf_counter() - t0) / len(rows)
    rep = score(rows, [p.slots() for p in parsed], [p.in_scope for p in parsed])
    calls = sum(p.llm_called for p in parsed)
    results[split] = (rep, sec, calls)
    print("\n" + format_report(rep, f"гибрид, {split}"))
    print(f"LLM вызывалась в {calls} из {len(rows)} запросов, в среднем {sec:.2f} с на запрос")
    if split == "holdout":
        print("ошибки:", rep.errors)
        print("отброшено «заземлением»:", sum(len([n for n in p.notes if 'отброшено' in n]) for p in parsed))

# 3. Сводная таблица на holdout
rows = load_requests("holdout")
t0 = time.perf_counter()
rr = [extract_rules(x["text"]) for x in rows]
rules_sec = (time.perf_counter() - t0) / len(rows)
rules = score(rows, [x.slots for x in rr], [x.in_scope for x in rr]).summary()
llm_path = OUT / "llm_few-shot_holdout.json"
llm_s = json.loads(llm_path.read_text()) if llm_path.exists() else None
hyb, hyb_sec, _ = results["holdout"]
print(f"\n{'подход':22} {'P':>6} {'R':>6} {'F1':>6} {'EM':>6} {'scope':>6} {'с/запрос':>9}")
print(f"{'правила':22} {rules['P']:6.3f} {rules['R']:6.3f} {rules['F1']:6.3f} {rules['EM']:6.3f} "
      f"{rules['scope_acc']:6.3f} {rules_sec:9.5f}")
if llm_s:
    print(f"{'LLM few-shot (09.2)':22} {llm_s['P']:6.3f} {llm_s['R']:6.3f} {llm_s['F1']:6.3f} {llm_s['EM']:6.3f} "
          f"{llm_s['scope_acc']:6.3f} {llm_s['p50_s']:9.2f}")
h = hyb.summary()
print(f"{'гибрид':22} {h['P']:6.3f} {h['R']:6.3f} {h['F1']:6.3f} {h['EM']:6.3f} {h['scope_acc']:6.3f} {hyb_sec:9.2f}")
