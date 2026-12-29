"""Площадка: учебная таблица городов (UN-02, приложение А) и распознавание города в тексте.

Значения закреплены в корпусе: снеговой район, ветровой район, нормативная глубина
промерзания для суглинка (м). Для других грунтов глубину пересчитывает гл. 12 по UN-03.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from bimai.schemas import Site


@dataclass(frozen=True)
class CityClimate:
    snow: str
    wind: str
    frost_depth_loam_m: float


CITY_TABLE: dict[str, CityClimate] = {
    "Москва": CityClimate("III", "I", 1.4),
    "Санкт-Петербург": CityClimate("III", "II", 1.2),
    "Казань": CityClimate("IV", "II", 1.6),
    "Екатеринбург": CityClimate("III", "I", 1.8),
    "Новосибирск": CityClimate("IV", "III", 2.2),
    "Краснодар": CityClimate("II", "IV", 0.8),
    "Сочи": CityClimate("II", "IV", 0.4),
    "Красноярск": CityClimate("III", "III", 2.4),
    "Владивосток": CityClimate("II", "IV", 1.6),
    "Мурманск": CityClimate("V", "IV", 2.0),
}

# основа слова + синонимы. (?![а-я]) после основы с \w* — любое окончание падежа и опечатки в нём.
# Отрицательные просмотры отсекают области: «Краснодарский край», «Мурманская область».
CITY_PATTERNS: list[tuple[str, str]] = [
    ("Санкт-Петербург", r"санкт-петербург\w*|петербург\w*|питер\w*|спб"),
    ("Москва", r"москв\w*|мск"),
    ("Казань", r"казан\w*"),
    ("Екатеринбург", r"екатеринбург\w*|екб"),
    ("Новосибирск", r"новосибирск(?!ая|ой|ую)\w*"),
    ("Краснодар", r"краснодар(?!ск)\w*"),
    ("Сочи", r"сочи"),
    ("Красноярск", r"красноярск(?!ий|ого|ом)\w*"),
    ("Владивосток", r"владивосток\w*"),
    ("Мурманск", r"мурманск(?!ая|ой|ую)\w*"),
    # города вне учебной таблицы: распознаём, но районы спросим у пользователя
    ("Тула", r"тул[аеуы]"),
    ("Пермь", r"перм[ьи]"),
    ("Омск", r"омск\w*"),
    ("Самара", r"самар[аеуы]"),
    ("Уфа", r"уф[аеуы]"),
    ("Воронеж", r"воронеж\w*"),
    ("Нижний Новгород", r"нижн\w+\s+новгород\w*|нижн\w+"),
]
_CITY_RE = [(name, re.compile(rf"(?<![а-я-])(?:{pat})(?![а-я])")) for name, pat in CITY_PATTERNS]


def find_city(text: str) -> str | None:
    """Первый по позиции город в тексте (в любом падеже) или None."""
    s = text.lower().replace("ё", "е")
    best: tuple[int, str] | None = None
    for name, rx in _CITY_RE:
        m = rx.search(s)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), name)
    return best[1] if best else None


def canonical_city(name: str | None) -> str | None:
    """Приводит ответ LLM («Казани», «spb», «г. Москва») к каноническому имени, если узнаём."""
    if not name:
        return None
    return find_city(name) or name.strip()


def enrich_site(site: Site) -> tuple[Site, list[str]]:
    """Заполняет районы и глубину промерзания из таблицы. Возвращает (site, замечания)."""
    notes: list[str] = []
    if not site.city:
        return site, notes
    c = CITY_TABLE.get(site.city)
    if c is None:
        notes.append(f"город «{site.city}» нет в учебной таблице UN-02 прил. А")
        return site, notes
    upd = {"snow_district": c.snow, "wind_district": c.wind, "frost_depth_m": c.frost_depth_loam_m}
    notes.append(
        f"{site.city}: снеговой район {c.snow}, ветровой {c.wind}, "
        f"промерзание {c.frost_depth_loam_m} м (для суглинка; UN-02 прил. А)"
    )
    return site.model_copy(update=upd), notes
