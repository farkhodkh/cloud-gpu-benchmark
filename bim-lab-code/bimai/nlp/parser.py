"""Гибридный разбор запроса: текст → ProjectRequest + уточняющие вопросы.

    текст ─► фильтр «по теме» ─► правила ─┬─ все обязательные слоты есть ──────────────┐
                                          └─ есть пробелы ─► LLM ─► «заземление» ─► слияние
                                                                                        │
    вопросы ◄─ missing ◄─ Site из таблицы городов ◄─ проверки согласованности ◄────────┘

Правила имеют приоритет: они точнее. LLM только заполняет пустые слоты, и её значение
принимается, если оно «заземлено» в тексте: число встречается в тексте, для категориальных
слотов в тексте есть слово-подсказка. Так гибрид получает полноту LLM без её галлюцинаций.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from bimai.interfaces import LLMClient
from bimai.schemas import ProjectRequest, Site

from .llm_extract import extract_llm
from .normalize import normalize, numbers_in
from .rules import SLOTS, extract_rules
from .site import CITY_TABLE, enrich_site

REQUIRED = ["building_type", "floors", "length_m", "width_m", "structural_system", "site.city", "site.soil"]

QUESTIONS = {
    "building_type": "Какое назначение здания: многоквартирный жилой дом, частный дом, офис, школа или склад?",
    "floors": "Сколько надземных этажей?",
    "dims": "Какие размеры здания в плане (длина × ширина, м)?",
    "structural_system": "Какая конструктивная система: монолитный ж/б каркас, кирпичные стены, сборные панели или металлокаркас?",
    "site.city": "В каком городе площадка? От этого зависят снеговой и ветровой районы и глубина промерзания.",
    "site.soil": "Какой грунт в основании: песок, супесь, суглинок или глина? (если изысканий нет — так и напишите)",
}

# подсказки в тексте, без которых значение LLM для категориального слота не принимается
CUES = {
    "structural_system": r"каркас|стен|кирпич|панел|монолит|стал|металл|бетон|ж/?б",
    "soil": r"грунт|пес|супес|сугл|глин",
    "has_basement": r"подвал|цокол|подзем|техпод",
}

# значения по умолчанию для необязательных слотов — не подставляем молча, а сообщаем
DEFAULTS = {"floor_height_m": 3.0, "has_basement": False}


@dataclass
class ParseResult:
    request: ProjectRequest
    in_scope: bool
    sources: dict[str, str] = field(default_factory=dict)
    questions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    llm_called: bool = False

    def slots(self) -> dict[str, Any]:
        return request_to_slots(self.request)


def request_to_slots(req: ProjectRequest) -> dict[str, Any]:
    d = req.model_dump(mode="json")
    out = {k: d.get(k) for k in SLOTS if k not in ("city", "soil")}
    out["city"], out["soil"] = d["site"]["city"], d["site"]["soil"]
    return out


NUMERIC_SLOTS = ("floors", "apartments", "length_m", "width_m", "total_area_m2", "floor_height_m")
NOT_A_CITY = re.compile(r"кра[йя]|област|район|регион|подмосков")


def _grounded(slot: str, value: Any, text: str, nums: set[float], taken: dict[float, str]) -> bool:
    """Есть ли у значения LLM опора в тексте.
    taken — числа, уже занятые слотами правил: 4200 из «S=4200 м2» не может стать длиной."""
    if value is None:
        return False
    if slot in NUMERIC_SLOTS:
        v = float(value)
        in_text = any(abs(v - n) < 1e-6 for n in nums)
        return in_text and taken.get(v, slot) == slot
    if slot in CUES:
        return re.search(CUES[slot], normalize(text)) is not None
    if slot == "city":
        v = str(value).lower().replace("ё", "е")
        if NOT_A_CITY.search(v):
            return False
        return value in CITY_TABLE or re.search(rf"(?<![а-я]){re.escape(v[:4])}", text.lower().replace("ё", "е")) is not None
    return True                                      # building_type: доверяем семантике LLM


def check_consistency(s: dict[str, Any]) -> list[str]:
    w: list[str] = []
    L, W, n, area = s["length_m"], s["width_m"], s["floors"], s["total_area_m2"]
    if L and W and n and area:
        ratio = area / (L * W * n)
        if not 0.6 <= ratio <= 1.1:
            w.append(f"площадь {area:g} м² не согласуется с {L:g}×{W:g} м × {n} эт. = {L * W * n:g} м² "
                     f"(отношение {ratio:.2f}, ожидается 0.6–1.1)")
    if s["building_type"] == "residential" and s["floor_height_m"] and s["floor_height_m"] < 2.8:
        w.append(f"высота этажа {s['floor_height_m']} м < 2.8 м (UN-01, жилые здания)")
    if s["building_type"] == "private_house" and n and n > 3:
        w.append(f"частный дом в {n} этажей: для ИЖС допускается не более 3 надземных этажей")
    if s["apartments"] and s["building_type"] not in (None, "residential"):
        w.append(f"указаны квартиры ({s['apartments']}), но тип здания {s['building_type']}")
    if s["floor_height_m"] and n:
        h = s["floor_height_m"] * (n - 1)
        if h > 28:
            w.append(f"отметка пола верхнего этажа ≈ {h:g} м > 28 м: два лифта (UN-01), "
                     "незадымляемые лестничные клетки (UN-06)")
    return w


def parse_request(text: str, llm: LLMClient | None = None, *,
                  llm_policy: Literal["gaps", "always", "never"] = "gaps",
                  few_shot: bool = True, max_questions: int = 3) -> ParseResult:
    rr = extract_rules(text)
    if not rr.in_scope:
        return ParseResult(ProjectRequest(raw_text=text), False,
                           questions=["Я помогаю с проектированием зданий. Опишите объект: назначение, "
                                      "этажность, размеры, город, конструктивную систему."])
    slots = dict(rr.slots)
    sources = {k: "rules" for k, v in slots.items() if v is not None}
    res = ParseResult(ProjectRequest(raw_text=text), True)

    gaps = [k for k in REQUIRED if slots[k.removeprefix("site.")] is None]
    if llm is not None and llm_policy != "never" and (gaps or llm_policy == "always"):
        res.llm_called = True
        ex = extract_llm(text, llm, few_shot=few_shot)
        nums = numbers_in(text)
        taken = {float(slots[k]): k for k in NUMERIC_SLOTS if slots[k] is not None}
        cand = dict(ex.slots)
        if (cand["length_m"] is None) != (cand["width_m"] is None):
            # одна сторона без второй — почти всегда это площадь или число квартир не в том поле
            res.notes.append(f"LLM: одна сторона без другой ({cand['length_m']}, {cand['width_m']}) — отброшено")
            cand["length_m"] = cand["width_m"] = None
        if any(f.startswith("floors_range") for f in rr.flags):
            cand["floors"] = None                    # переменная этажность: число не выбираем за пользователя
        for k in SLOTS:
            v = cand.get(k)
            if v is None:
                continue
            if slots[k] is None:
                if _grounded(k, v, text, nums, taken):
                    slots[k], sources[k] = v, "llm"
                    if k in NUMERIC_SLOTS:
                        taken.setdefault(float(v), k)
                else:
                    res.notes.append(f"LLM: {k}={v!r} отброшено — нет опоры в тексте")
            elif v != slots[k]:
                res.conflicts.append(f"{k}: правила={slots[k]!r}, LLM={v!r} → оставлено значение правил")
        if slots["length_m"] and slots["width_m"] and slots["length_m"] < slots["width_m"]:
            slots["length_m"], slots["width_m"] = slots["width_m"], slots["length_m"]

    for f in rr.flags:
        if f.startswith("floors_range"):
            res.warnings.append(f"переменная этажность ({f.split(':')[1]}): этажность не задана однозначно")
    res.warnings += check_consistency(slots)

    site, site_notes = enrich_site(Site(city=slots["city"], soil=slots["soil"]))
    res.notes += site_notes
    req_fields = {k: slots[k] for k in SLOTS if k not in ("city", "soil")}
    missing = [k for k in REQUIRED if slots[k.removeprefix("site.")] is None]
    res.request = ProjectRequest(raw_text=text, site=site, missing=missing, **req_fields)
    res.sources = sources

    for k, v in DEFAULTS.items():
        if slots[k] is None:
            res.assumptions.append(f"{k} не указан — будет принято {v}")

    qs: list[str] = []
    for k in missing:
        key = "dims" if k in ("length_m", "width_m") else k
        q = QUESTIONS[key]
        if key == "dims" and slots["total_area_m2"]:
            q = f"Общая площадь {slots['total_area_m2']:g} м² известна. Какие размеры в плане (длина × ширина, м)?"
        if q not in qs:
            qs.append(q)
    if slots["city"] and slots["city"] not in CITY_TABLE:
        qs.insert(0, f"Города «{slots['city']}» нет в учебной таблице: укажите снеговой и ветровой районы "
                     "и глубину промерзания (или ближайший город из таблицы).")
    if any("переменная этажность" in w for w in res.warnings):
        qs.insert(0, "Этажность переменная: сколько этажей в каждой секции? Начнём с самой высокой?")
    res.questions = qs[:max_questions]
    return res
