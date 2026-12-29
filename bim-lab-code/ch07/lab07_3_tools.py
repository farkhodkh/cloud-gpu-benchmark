# ch07/lab07_3_tools.py
"""Лаба 07.3. Цикл вызова инструментов: search_norms, get_city_climate, get_snow_load.

Числа считает код (инструменты), модель решает, что вызвать, и формулирует ответ. Проверяем на 6 задачах,
вызвала ли Qwen3-0.6B нужные инструменты с правильными аргументами и попало ли верное число в ответ.
В конце — тот же цикл с Claude (AnthropicClient): код готов, запускается при наличии ключа.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel, Field  # noqa: E402

from bimai.chunking import chunk_by_clause  # noqa: E402
from bimai.corpus import load_clauses  # noqa: E402
from bimai.llm import AnthropicClient, HFLocalClient, LLMConfigError, tool_loop  # noqa: E402
from bimai.rag import Bm25Retriever, cite_tag, md_rows  # noqa: E402

OUT = Path("runs/ch07")
OUT.mkdir(parents=True, exist_ok=True)
clauses = load_clauses()
chunks = chunk_by_clause(clauses)
bm25 = Bm25Retriever(chunks, mode="lemma")
by_id = {(c.doc_id, c.clause_id): c for c in clauses}


class SearchArgs(BaseModel):
    query: str = Field(description="запрос к нормам на русском")


class CityArgs(BaseModel):
    city: str = Field(description="город в именительном падеже, например 'Казань'")


class SnowArgs(BaseModel):
    district: str = Field(description="снеговой район римскими цифрами: I … VIII")


def search_norms(a: SearchArgs) -> str:
    return "\n".join(f"{cite_tag(h.chunk)} {h.chunk.text.split(chr(10), 1)[-1][:300]}" for h in bm25.retrieve(a.query, 3))


def get_city_climate(a: CityArgs) -> dict:
    for row in md_rows(by_id[("UN-02", "10.2")].text)[1:]:
        if row[0].lower() == a.city.strip().lower():
            return {"city": row[0], "snow_district": row[1], "wind_district": row[2], "frost_depth_m": float(row[3]),
                    "source": "UN-02 п. 10.2"}
    return {"error": f"города {a.city!r} нет в таблице UN-02 п. 10.2"}


def get_snow_load(a: SnowArgs) -> dict:
    rows = md_rows(by_id[("UN-02", "6.2")].text)
    header, values = rows[0][1:], rows[1][1:]
    d = a.district.strip().upper()
    if d not in header:
        return {"error": f"нет района {a.district!r}; допустимо {header}"}
    sg = float(values[header.index(d)])
    return {"district": d, "Sg_kPa": sg, "S0_flat_roof_kPa": sg, "design_kPa": round(sg * 1.4, 2),
            "source": "UN-02 пп. 6.2–6.4"}


TOOLS = {"search_norms": (SearchArgs, search_norms), "get_city_climate": (CityArgs, get_city_climate),
         "get_snow_load": (SnowArgs, get_snow_load)}
DESCR = {"search_norms": "Поиск пунктов учебных норм UN-01…UN-09 по тексту запроса",
         "get_city_climate": "Снеговой и ветровой район и глубина промерзания для города (UN-02 прил. А)",
         "get_snow_load": "Снеговая нагрузка для снегового района: Sg, S0 плоской кровли и расчётное значение"}
SYSTEM = ("Ты помощник проектировщика. Числа о нормах бери ТОЛЬКО из результатов инструментов, сам не считай. "
          "Если нужен район города — вызови get_city_climate, снеговая нагрузка — get_snow_load. "
          "В ответе укажи источник.")
TASKS = [
    ("Какой снеговой район в Казани?", ["get_city_climate"], ("IV",)),
    ("Какая нормативная глубина промерзания суглинка в Новосибирске?", ["get_city_climate"], ("2.2",)),
    ("Какой вес снегового покрова Sg для V снегового района?", ["get_snow_load"], ("2.5",)),
    ("Какая расчётная снеговая нагрузка на плоскую кровлю в Казани?", ["get_city_climate", "get_snow_load"], ("2.8",)),
    ("Какая минимальная ширина марша лестницы в жилом доме?", ["search_norms"], ("1.05",)),
    ("Сколько лифтов нужно, если отметка пола верхнего этажа 30 м?", ["search_norms"], ("двух", "два", "2 лифт")),
]


def run(llm, label: str) -> list[dict]:
    print(f"\n== {label}")
    out = []
    for q, need, expect in TASKS:
        t0 = time.time()
        res = tool_loop(llm, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}], TOOLS,
                        descriptions=DESCR, max_steps=4, max_tokens=300)
        names = [c["name"] for c in res.calls]
        ok_tools = all(n in names for n in need)
        ok_answer = any(e.lower() in res.answer.lower() for e in expect)
        out.append({"q": q, "calls": res.calls, "answer": res.answer, "ok_tools": ok_tools, "ok_answer": ok_answer})
        args = "; ".join(f"{c['name']}({json.dumps(c['arguments'], ensure_ascii=False)})"
                         f"{'' if c['ok'] else ' ✗'}" for c in res.calls) or "— без вызовов"
        print(f"- {q}\n  вызовы: {args}\n  ответ: {res.answer[:140]!r}\n  "
              f"инструменты {'OK' if ok_tools else 'нет'}, число в ответе {'OK' if ok_answer else 'нет'}, "
              f"шагов {res.steps}, {time.time() - t0:.1f} с")
    print(f"ИТОГО {label}: нужные инструменты в {sum(r['ok_tools'] for r in out)}/{len(out)}, "
          f"верное значение в ответе в {sum(r['ok_answer'] for r in out)}/{len(out)}")
    return out


results = {"qwen3-0.6b": run(HFLocalClient(), "Qwen3-0.6B (локально, transformers)")}
try:
    results["claude"] = run(AnthropicClient("claude-opus-5-5", effort="low"), "Claude Opus 5.5 (API)")
except LLMConfigError as e:
    print(f"\n== Claude: пропущено — {e}")
(OUT / "tools.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
