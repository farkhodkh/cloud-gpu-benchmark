"""Извлечение слотов правилами: регулярные выражения + словари.

Плюсы правил: точность, скорость (микросекунды), объяснимость (для каждого слота
сохраняем фрагмент текста — evidence), нет галлюцинаций. Минус: полнота. Всё, что
автор правил не предусмотрел («подвал не нужен», «админестративное»), теряется.

Все слоты возвращаются в «плоском» словаре: ключи как в ProjectRequest,
плюс `city` и `soil` (уходят в Site).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .normalize import normalize
from .site import find_city

SLOTS = [
    "building_type", "floors", "floor_height_m", "length_m", "width_m", "total_area_m2",
    "apartments", "structural_system", "has_basement", "city", "soil",
]

NUM = r"\d+(?:\.\d+)?"

# порядок важен: первое совпадение по списку выигрывает
BUILDING_TYPES: list[tuple[str, str]] = [
    ("private_house", r"частн\w*\s+(?:жил\w*\s+)?дом|коттедж\w*|индивидуальн\w*\s+жил\w*|\bижс\b|домик\w*|дом\w*\s+для\s+семьи|дачн\w*\s+дом"),
    ("school", r"школ\w*"),
    ("office", r"офис\w*|бизнес-центр\w*|\bбц\b|административн\w*"),
    ("warehouse", r"склад\w*|логистическ\w*\s+комплекс|ангар\w*"),
    ("residential", r"многоквартирн\w*|жил\w*\s+(?:дом|здани|комплекс)|\bжк\b|\d+-этажк\w*|квартир"),
]

STRUCTURAL: list[tuple[str, str]] = [
    ("precast_panels", r"панел\w*|сборн\w*\s+(?:ж/?б|железобетон)\w*"),
    ("steel_frame", r"металл\w*|\bстал[ьи]\b|стальн\w*|\bлстк\b"),
    ("brick_walls", r"кирпич\w*"),
    ("monolithic_frame", r"монолит\w*|ж/?б\s+каркас|железобетонн\w*\s+каркас"),
]

SOILS: list[tuple[str, str]] = [
    ("loam", r"\bсугл\w*"),
    ("sandy_loam", r"\bсупес\w*"),
    ("clay", r"(?<![а-я])глин\w*"),
    ("sand", r"\bпес(?:ок|к\w*|ч\w*)"),
]

BUILDING_CUES = re.compile(
    r"дом|здани|этаж|склад|офис|школ|коттедж|квартир|\bжк\b|\bбц\b|корпус|проект|строит|детск\w+\s+сад"
)
OFF_TOPIC_CUES = re.compile(r"переведи|стих|анекдот|рецепт|приготов|погод|фильм|курс\w*\s+валют")


@dataclass
class RuleResult:
    slots: dict[str, Any]
    in_scope: bool
    evidence: dict[str, str] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    normalized: str = ""


def _first(patterns: list[tuple[str, str]], s: str) -> tuple[str | None, str]:
    for value, pat in patterns:
        if m := re.search(pat, s):
            return value, m.group(0)
    return None, ""


def _floors(s: str, flags: list[str]) -> tuple[int | None, str]:
    if m := re.search(r"(\d+)\s*-\s*(\d+)\s*этаж", s):         # «9-12 этажей» — переменная этажность
        flags.append(f"floors_range:{m.group(1)}-{m.group(2)}")
        return None, m.group(0)
    pats = [
        r"(\d+)(?:-?(?:ти|ми|х|и))?[\s-]*этаж(?:н|к)\w*",          # 9-этажный, 10-ти этажный, 9-этажка
        r"(\d+)\s*(?:этаж\w*|эт\b\.?)",                           # 9 этажей, 9 эт., 12 эт
        r"этаж\w*\s*[-:=]?\s*(\d+)(?![\d.]|\s*(?:м\b|м\d|x))",       # этажей 5
    ]
    for p in pats:
        if m := re.search(p, s):
            n = int(m.group(1))
            if 1 <= n <= 100:
                return n, m.group(0)
    return None, ""


def _floor_height(s: str, floors: int | None, btype: str | None) -> tuple[float | None, str]:
    pats = [
        rf"высот\w*\s+(?:типов\w*\s+)?этаж\w*\s*[-:=]?\s*({NUM})",  # высота этажа 3.6 м
        rf"этаж\w*\s*[-:=]?\s*({NUM})\s*м\b",                       # этаж 3 м
        rf"({NUM})\s*м\.?\s*этаж",                                  # 3 м этаж
    ]
    if floors in (None, 1) and btype in (None, "warehouse"):
        pats.append(rf"высот\w*\s*[-:=]?\s*({NUM})\s*м\b")         # склад: «высота 7.2 м»
    for p in pats:
        if m := re.search(p, s):
            v = float(m.group(1))
            if 2.0 < v < 8.0:
                return v, m.group(0)
    return None, ""


def _dims(s: str) -> tuple[float | None, float | None, str]:
    for m in re.finditer(rf"({NUM})x({NUM})", s):
        a, b = float(m.group(1)), float(m.group(2))
        if 3 <= a <= 300 and 3 <= b <= 300:
            return max(a, b), min(a, b), m.group(0)
    return None, None, ""


def _area(s: str) -> tuple[float | None, str]:
    pats = [
        rf"s\s*=\s*({NUM})",
        rf"({NUM})\s*м2",
        rf"площад\w*\s*[-:=~]?\s*(?:около\s*)?~?\s*({NUM})(?![\d.x])",
    ]
    for p in pats:
        if m := re.search(p, s):
            v = float(m.group(1))
            if v >= 10:
                return v, m.group(0)
    return None, ""


def _apartments(s: str) -> tuple[int | None, str]:
    for p in (r"(\d+)\s*квартир", r"квартир\w*\s*[-:]?\s*(\d+)"):
        if m := re.search(p, s):
            return int(m.group(1)), m.group(0)
    return None, ""


def _basement(s: str) -> tuple[bool | None, str]:
    if m := re.search(r"без\s+подвал\w*|нет\s+подвал\w*", s):
        return False, m.group(0)
    if m := re.search(r"подвал\w*|цокол\w*|техподпол\w*|подземн\w*", s):
        return True, m.group(0)
    return None, ""


def extract_rules(text: str) -> RuleResult:
    s = normalize(text)
    flags: list[str] = []
    ev: dict[str, str] = {}
    slots: dict[str, Any] = dict.fromkeys(SLOTS)

    in_scope = bool(BUILDING_CUES.search(s)) and not OFF_TOPIC_CUES.search(s)
    if not in_scope:
        return RuleResult(slots, False, ev, ["off_topic"], s)

    slots["building_type"], ev["building_type"] = _first(BUILDING_TYPES, s)
    slots["floors"], ev["floors"] = _floors(s, flags)
    if slots["building_type"] is None and re.search(r"\bдом\b", s) and slots["floors"]:
        # «дом 9 этажей»: многоэтажный — многоквартирный, 1–3 этажа — индивидуальный
        slots["building_type"] = "residential" if slots["floors"] >= 4 else "private_house"
        ev["building_type"] = f"дом + {slots['floors']} эт."
    slots["floor_height_m"], ev["floor_height_m"] = _floor_height(s, slots["floors"], slots["building_type"])
    slots["length_m"], slots["width_m"], ev["dims"] = _dims(s)
    slots["total_area_m2"], ev["total_area_m2"] = _area(s)
    slots["apartments"], ev["apartments"] = _apartments(s)
    slots["structural_system"], ev["structural_system"] = _first(STRUCTURAL, s)
    slots["has_basement"], ev["has_basement"] = _basement(s)
    slots["city"] = find_city(text)
    slots["soil"], ev["soil"] = _first(SOILS, s)
    return RuleResult(slots, True, {k: v for k, v in ev.items() if v}, flags, s)
