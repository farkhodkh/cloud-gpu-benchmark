# ch09/lab09_1_rules.py
"""Лаб 09.1. Разбор запроса правилами: нормализация → регулярки → слоты; метрики на dev и holdout."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import time

from bimai.nlp.metrics import format_report, load_requests, score
from bimai.nlp.normalize import normalize
from bimai.nlp.rules import extract_rules

OUT = Path("runs/ch09")
OUT.mkdir(parents=True, exist_ok=True)

# 1. Нормализация на трудных примерах
for s in ["Девятиэтажка во Владивостоке, 60х12", "двадцатипятиэтажный дом",
          "36м на 21м, 48×13,5 м", "общей площадью 15 300 кв.м", "S=3 600 м²", "220 метров квадратных"]:
    print(f"{s!r:45} → {normalize(s)!r}")

# 2. Один запрос подробно: слоты и фрагмент текста, на который опирается каждый слот
r = extract_rules("Жилой дом 9 этажей в Казани, 36×14 м, монолитный каркас, суглинок")
print("\nслоты:", {k: v for k, v in r.slots.items() if v is not None})
print("evidence:", r.evidence)

# 3. Метрики на dev (по нему писались правила) и holdout (его автор правил не видел)
for split in ("dev", "holdout"):
    rows = load_requests(split)
    t0 = time.perf_counter()
    res = [extract_rules(x["text"]) for x in rows]
    ms = (time.perf_counter() - t0) / len(rows) * 1000
    rep = score(rows, [x.slots for x in res], [x.in_scope for x in res])
    print("\n" + format_report(rep, f"правила, {split}") + f"\nсреднее время на запрос: {ms:.2f} мс")
    if rep.errors:
        print("ошибки (id, слот, предсказано, эталон):")
        for e in rep.errors:
            print("  ", e)
    (OUT / f"rules_{split}.json").write_text(json.dumps(rep.summary(), ensure_ascii=False, indent=1))
