"""Извлечение слотов с помощью LLM (любой LLMClient из interfaces.py).

Схема ответа — плоский JSON `ExtractedSlots`. Конвейер:
    сообщения (system + few-shot + запрос) → client.chat → loads_lenient (ремонт JSON)
    → coerce_slots (синонимы enum, числа из строк, канонический город) → проверка pydantic.
Если клиент поддерживает structured output (vLLM guided JSON, Claude tools — гл. 07),
передайте use_schema=True: тогда модель обязана вернуть JSON по схеме.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

from bimai.interfaces import LLMClient
from bimai.schemas import BuildingType, StructuralSystem

from .jsonrepair import loads_lenient
from .rules import SLOTS
from .site import canonical_city


class ExtractedSlots(BaseModel):
    """Что LLM должна вернуть. Всё необязательно: null = в тексте нет."""

    in_scope: bool = Field(True, description="запрос о проектировании здания?")
    building_type: BuildingType | None = None
    floors: int | None = None
    floor_height_m: float | None = None
    length_m: float | None = None
    width_m: float | None = None
    total_area_m2: float | None = None
    apartments: int | None = None
    structural_system: StructuralSystem | None = None
    has_basement: bool | None = None
    city: str | None = None
    soil: str | None = Field(None, description="sand | sandy_loam | loam | clay")


SYSTEM_PROMPT = """Ты извлекаешь параметры здания из запроса проектировщика. Ответь ТОЛЬКО JSON-объектом, без пояснений.
Ключи:
in_scope: true, если это запрос на проектирование здания, иначе false;
building_type: residential (многоквартирный жилой дом) | private_house (частный дом, коттедж) | office | school | warehouse | null;
floors: число надземных этажей | null;
floor_height_m: высота этажа в метрах | null;
length_m, width_m: размеры в плане в метрах, length_m — большая сторона | null;
total_area_m2: общая площадь в м² | null;
apartments: число квартир | null;
structural_system: monolithic_frame (монолитный каркас) | brick_walls (кирпич) | precast_panels (панели, сборный ж/б) | steel_frame (металлокаркас) | null;
has_basement: true (есть подвал, цоколь, подземный паркинг) | false (без подвала) | null;
city: город в именительном падеже | null;
soil: sand (песок) | sandy_loam (супесь) | loam (суглинок) | clay (глина) | null.
Если значения нет в тексте — пиши null. Ничего не придумывай."""

FEW_SHOT: list[tuple[str, dict[str, Any]]] = [
    ("Жилой дом 10 этажей в Омске, 50х16 м, кирпич, без подвала, грунт песок",
     {"in_scope": True, "building_type": "residential", "floors": 10, "floor_height_m": None, "length_m": 50,
      "width_m": 16, "total_area_m2": None, "apartments": None, "structural_system": "brick_walls",
      "has_basement": False, "city": "Омск", "soil": "sand"}),
    ("Подскажи рецепт блинов",
     {"in_scope": False, "building_type": None, "floors": None, "floor_height_m": None, "length_m": None,
      "width_m": None, "total_area_m2": None, "apartments": None, "structural_system": None,
      "has_basement": None, "city": None, "soil": None}),
]

ENUM_SYNONYMS: dict[str, dict[str, str]] = {
    "building_type": {
        "частн": "private_house", "коттедж": "private_house", "индивидуал": "private_house",
        "private": "private_house", "жил": "residential", "многоквартир": "residential", "apartment": "residential",
        "офис": "office", "административ": "office", "школ": "school", "склад": "warehouse",
    },
    "structural_system": {
        "монолит": "monolithic_frame", "monolith": "monolithic_frame", "concrete": "monolithic_frame",
        "кирпич": "brick_walls", "brick": "brick_walls", "панел": "precast_panels", "сборн": "precast_panels",
        "precast": "precast_panels", "panel": "precast_panels", "стал": "steel_frame", "металл": "steel_frame",
        "steel": "steel_frame",
    },
    "soil": {
        "суглин": "loam", "loam": "loam", "супес": "sandy_loam", "sandy": "sandy_loam",
        "глин": "clay", "clay": "clay", "пес": "sand", "sand": "sand",
    },
}
ENUM_VALUES = {
    "building_type": {e.value for e in BuildingType},
    "structural_system": {e.value for e in StructuralSystem},
    "soil": {"sand", "sandy_loam", "loam", "clay"},
}
NUMERIC = {"floors": int, "apartments": int, "floor_height_m": float, "length_m": float,
           "width_m": float, "total_area_m2": float}
NULLISH = {"", "null", "none", "нет данных", "неизвестно", "не указано", "n/a", "-"}


def build_messages(text: str, *, few_shot: bool = True, system: str = SYSTEM_PROMPT) -> list[dict[str, str]]:
    import json

    msgs = [{"role": "system", "content": system}]
    if few_shot:
        for q, a in FEW_SHOT:
            msgs += [{"role": "user", "content": q},
                     {"role": "assistant", "content": json.dumps(a, ensure_ascii=False)}]
    msgs.append({"role": "user", "content": text})
    return msgs


def _enum(slot: str, v: Any) -> str | None:
    s = str(v).strip().lower()
    if s in ENUM_VALUES[slot]:
        return s
    if slot == "soil" and s.startswith("sandy"):
        return "sandy_loam"
    for stem, val in ENUM_SYNONYMS[slot].items():   # порядок словаря: «суглин» раньше «глин»
        if stem in s:
            return val
    raise ValueError(f"{slot}: неизвестное значение {v!r}")


def _number(v: Any, typ: type) -> int | float:
    if isinstance(v, bool):
        raise ValueError("bool вместо числа")
    if isinstance(v, (int, float)):
        return typ(v)
    m = re.search(r"\d+(?:[.,]\d+)?", str(v).replace(" ", "").replace(" ", ""))
    if not m:
        raise ValueError(f"нет числа в {v!r}")
    return typ(float(m.group(0).replace(",", ".")))


def coerce_slots(obj: dict[str, Any]) -> tuple[dict[str, Any], bool, list[str]]:
    """Приводит «сырой» dict от LLM к плоским слотам. Возвращает (slots, in_scope, errors)."""
    errors: list[str] = []
    slots: dict[str, Any] = dict.fromkeys(SLOTS)
    site = obj.get("site") if isinstance(obj.get("site"), dict) else {}
    for k in SLOTS:
        v = obj.get(k, site.get(k))
        if v is None or (isinstance(v, str) and v.strip().lower() in NULLISH):
            continue
        try:
            if k in ENUM_VALUES:
                slots[k] = _enum(k, v)
            elif k in NUMERIC:
                slots[k] = _number(v, NUMERIC[k])
            elif k == "has_basement":
                slots[k] = v if isinstance(v, bool) else str(v).lower() in {"true", "да", "yes", "1"}
            elif k == "city":
                slots[k] = canonical_city(str(v))
        except ValueError as e:
            errors.append(str(e))
    # ограничения схемы ProjectRequest: недопустимое значение лучше выбросить, чем передать дальше
    if slots["floor_height_m"] is not None and not 2.0 < slots["floor_height_m"] < 8.0:
        errors.append(f"floor_height_m вне (2, 8): {slots['floor_height_m']}"); slots["floor_height_m"] = None
    if slots["floors"] is not None and not 1 <= slots["floors"] <= 100:
        errors.append(f"floors вне [1, 100]: {slots['floors']}"); slots["floors"] = None
    for k in ("length_m", "width_m", "total_area_m2", "apartments"):
        if slots[k] is not None and slots[k] <= 0:
            slots[k] = None
    if slots["length_m"] and slots["width_m"] and slots["length_m"] < slots["width_m"]:
        slots["length_m"], slots["width_m"] = slots["width_m"], slots["length_m"]
    scope = obj.get("in_scope", True)
    in_scope = scope if isinstance(scope, bool) else str(scope).lower() not in {"false", "нет", "no", "0"}
    return slots, in_scope, errors


@dataclass
class LLMExtraction:
    slots: dict[str, Any]
    in_scope: bool
    valid_json: bool
    raw: str
    latency_s: float
    output_tokens: int = 0
    errors: list[str] = field(default_factory=list)


def extract_llm(text: str, client: LLMClient, *, few_shot: bool = True, use_schema: bool = False,
                system: str = SYSTEM_PROMPT, max_tokens: int = 220) -> LLMExtraction:
    msgs = build_messages(text, few_shot=few_shot, system=system)
    t0 = time.perf_counter()
    res = client.chat(msgs, schema=ExtractedSlots if use_schema else None, temperature=0.0, max_tokens=max_tokens)
    dt = time.perf_counter() - t0
    try:
        obj = res.parsed.model_dump(mode="json") if res.parsed is not None else loads_lenient(res.text)
        slots, in_scope, errors = coerce_slots(obj)
        return LLMExtraction(slots, in_scope, True, res.text, dt, res.output_tokens, errors)
    except ValueError as e:
        return LLMExtraction(dict.fromkeys(SLOTS), True, False, res.text, dt, res.output_tokens, [str(e)])
