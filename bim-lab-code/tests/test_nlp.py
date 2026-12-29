"""Тесты гл. 09: нормализация, правила, ремонт JSON, LLM-извлечение (заглушка), гибрид, метрики, эталон."""
import json

import pytest

from bimai.interfaces import LLMResult
from bimai.nlp.jsonrepair import loads_lenient
from bimai.nlp.llm_extract import coerce_slots, extract_llm
from bimai.nlp.metrics import flat_gold, load_requests, same, score
from bimai.nlp.normalize import normalize, words_to_digits
from bimai.nlp.parser import parse_request
from bimai.nlp.rules import SLOTS, extract_rules
from bimai.nlp.site import find_city
from bimai.schemas import ProjectRequest, Site


class ScriptedLLM:
    """Детерминированный LLMClient: всегда возвращает заданный текст."""

    model = "scripted"

    def __init__(self, text: str):
        self.text = text
        self.calls = 0

    def chat(self, messages, *, schema=None, tools=None, temperature=0.0, max_tokens=1024):
        self.calls += 1
        return LLMResult(text=self.text, output_tokens=10, model=self.model)


@pytest.mark.parametrize("src,expected", [
    ("девятиэтажный дом", "9-этажный дом"),
    ("двадцатипятиэтажка", "25-этажка"),
    ("двадцать пять этажей", "25 этажей"),
    ("для семьи", "для семьи"),                         # «семь» внутри слова не трогаем
])
def test_words_to_digits(src, expected):
    assert words_to_digits(src) == expected


@pytest.mark.parametrize("src,expected", [
    ("36×14 м", "36x14 м"), ("36 на 14 м", "36x14 м"), ("36м на 21м", "36x21м"),
    ("48×13,5", "48x13.5"), ("650 кв. м", "650 м2"), ("S=3 600 м²", "s=3600 м2"),
    ("220 метров квадратных", "220 м2"), ("на 3 этажа размером 60х24", "на 3 этажа размером 60x24"),
])
def test_normalize(src, expected):
    assert normalize(src) == expected


@pytest.mark.parametrize("text,city", [
    ("в Казани", "Казань"), ("в Казане", "Казань"), ("Питер", "Санкт-Петербург"), ("СПб", "Санкт-Петербург"),
    ("во Владивостоке", "Владивосток"), ("Краснодарский край", None), ("Подмосковье", None), ("в Туле", "Тула"),
])
def test_find_city(text, city):
    assert find_city(text) == city


def test_rules_full_example():
    r = extract_rules("Жилой дом 9 этажей в Казани, 36×14 м, монолитный каркас, суглинок, без подвала")
    assert r.in_scope
    assert r.slots == {"building_type": "residential", "floors": 9, "floor_height_m": None, "length_m": 36.0,
                       "width_m": 14.0, "total_area_m2": None, "apartments": None,
                       "structural_system": "monolithic_frame", "has_basement": False, "city": "Казань",
                       "soil": "loam"}


def test_rules_tricky():
    r = extract_rules("Склад-холодильник 60 на 30, высота 6 м")
    assert r.slots["floor_height_m"] == 6.0 and r.slots["floors"] is None
    assert extract_rules("дом, грунт суглинок").slots["soil"] == "loam"          # не «глина»
    assert extract_rules("дом, сборный железобетон").slots["structural_system"] == "precast_panels"
    assert extract_rules("дом 9 этажей казань").slots["building_type"] == "residential"
    assert extract_rules("жилой дом 9–12 этажей").slots["floors"] is None
    assert not extract_rules("Какая погода в Казани?").in_scope


def test_jsonrepair():
    assert loads_lenient('```json\n{"a": 1,}\n```') == {"a": 1}
    assert loads_lenient("<think>хм</think> Ответ: {'a': None, 'b': True}") == {"a": None, "b": True}
    assert loads_lenient('{"floors": 9, "city": "Казань"') == {"floors": 9, "city": "Казань"}
    with pytest.raises(ValueError):
        loads_lenient("нет json")


def test_coerce_slots():
    slots, scope, errors = coerce_slots({"building_type": "жилой", "floors": "9 этажей", "length_m": 14,
                                         "width_m": "36 м", "soil": "суглинок", "structural_system": "monolith",
                                         "floor_height_m": 12, "city": "Казани", "in_scope": "true"})
    assert slots["building_type"] == "residential" and slots["floors"] == 9
    assert (slots["length_m"], slots["width_m"]) == (36.0, 14.0)              # длина — большая сторона
    assert slots["soil"] == "loam" and slots["structural_system"] == "monolithic_frame"
    assert slots["floor_height_m"] is None and errors                         # 12 м вне (2, 8)
    assert slots["city"] == "Казань" and scope is True


def test_extract_llm_invalid_json():
    ex = extract_llm("дом", ScriptedLLM("извините, не могу"))
    assert not ex.valid_json and all(v is None for v in ex.slots.values())


def test_parser_grounding_and_questions():
    llm = ScriptedLLM(json.dumps({"in_scope": True, "building_type": "office", "floors": 4, "soil": "sand",
                                  "length_m": 5000, "width_m": None, "has_basement": False}))
    r = parse_request("Админестративное здание в 4 этажа, площадь 5000 м2, Новосибирск", llm)
    assert llm.calls == 1
    assert r.request.building_type == "office" and r.sources["building_type"] == "llm"
    assert r.request.site.soil is None                    # «песок» не заземлён в тексте
    assert r.request.length_m is None                     # одна сторона, к тому же число занято площадью
    assert r.request.has_basement is None
    assert r.request.site.snow_district == "IV" and r.request.site.frost_depth_m == 2.2
    assert "site.soil" in r.request.missing and r.questions


def test_parser_no_llm_call_when_complete():
    llm = ScriptedLLM("{}")
    r = parse_request("Жилой дом 9 этажей в Казани, 36×14 м, монолитный каркас, суглинок", llm)
    assert llm.calls == 0 and r.request.missing == [] and r.questions == []


def test_parser_off_topic_and_consistency():
    assert not parse_request("Напиши стихотворение про бетон").in_scope
    r = parse_request("Офисное здание в Туле, 4 этажа, площадь 5000 м2, 30x20, кирпич, песок")
    assert any("не согласуется" in w for w in r.warnings)
    assert any("Тула" in q for q in r.questions)


def test_metrics():
    rows = [{"id": "x", "in_scope": True, "gold": {**dict.fromkeys(SLOTS[:-2]), "floors": 9,
                                                    "site": {"city": "Казань", "soil": None}}}]
    pred = {**dict.fromkeys(SLOTS), "floors": 9, "city": "Москва", "soil": "loam"}
    rep = score(rows, [pred], [True])
    assert rep.tp["floors"] == 1 and rep.fp["city"] == 1 and rep.fn["city"] == 1 and rep.fp["soil"] == 1
    assert rep.exact_match == 0.0
    assert same(36, 36.2) and not same(36, 37) and not same(True, 1)


def test_golden_file():
    rows = load_requests()
    assert len(rows) == 60
    assert sum(r["split"] == "dev" for r in rows) == 40 and sum(r["split"] == "holdout" for r in rows) == 20
    assert sum(not r["in_scope"] for r in rows) >= 6
    for r in rows:
        g = flat_gold(r)
        req = {k: g[k] for k in SLOTS if k not in ("city", "soil")}
        ProjectRequest(raw_text=r["text"], site=Site(city=g["city"], soil=g["soil"]), **req)
        if g["length_m"] and g["width_m"]:
            assert g["length_m"] >= g["width_m"]
