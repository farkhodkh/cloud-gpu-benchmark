"""Эталонная спецификация для лаб гл. 12–13: 9-этажный жилой дом в Казани, 36×14 м, монолитный каркас, суглинок.

В полном конвейере ProjectSpec приходит из гл. 06–09 (разбор запроса + RAG по нормам). Здесь она собрана
вручную, чтобы главы 12–13 можно было проходить независимо от LLM и векторного индекса.
"""
from __future__ import annotations

from pathlib import Path

from bimai.calc.citations import cite
from bimai.schemas import (BuildingType, DocSection, ProjectRequest, ProjectSpec, Requirement, Site,
                           StructuralSystem)

SAMPLE_TEXT = "Жилой дом 9 этажей в Казани, 36×14 м, монолитный каркас, суглинок"


def sample_request(**changes) -> ProjectRequest:
    data = dict(raw_text=SAMPLE_TEXT, building_type=BuildingType.residential, floors=9, floor_height_m=3.0,
                length_m=36.0, width_m=14.0, structural_system=StructuralSystem.monolithic_frame,
                has_basement=False, site=Site(city="Казань", soil="loam"))
    data.update(changes)
    return ProjectRequest(**data)


def sample_spec(**changes) -> ProjectSpec:
    """changes — поля ProjectRequest, которые нужно поменять (например floors=5 или site=Site(...))."""
    return ProjectSpec(
        request=sample_request(**changes),
        requirements=[
            Requirement(topic="снеговая нагрузка", statement="Казань — IV снеговой район, Sg = 2.0 кПа",
                        value=2.0, unit="кПа", citations=[cite("cities"), cite("snow_sg")]),
            Requirement(topic="полезная нагрузка", statement="Квартиры — 1.5 кПа, коридоры и лестницы — 3.0 кПа",
                        value=1.5, unit="кПа", citations=[cite("live")]),
            Requirement(topic="высота этажа", statement="Высота этажа не менее 2.8 м", value=2.8, unit="м",
                        citations=[cite("floor_height")]),
            Requirement(topic="лифты", statement="При отметке пола верхнего этажа более 12 м — не менее одного лифта",
                        value=12.0, unit="м", citations=[cite("lifts")]),
            Requirement(topic="толщина плиты", statement="Плита перекрытия не менее 0.16 м и не менее L/30",
                        value=0.16, unit="м", citations=[cite("slab_thickness")]),
            Requirement(topic="глубина заложения", statement="В суглинке — не менее нормативной глубины промерзания 1.6 м",
                        value=1.6, unit="м", citations=[cite("frost_depth"), cite("cities")]),
            Requirement(topic="основание", statement="R0 суглинка 220 кПа, R по формуле UN-03 п. 5.2",
                        value=220.0, unit="кПа", citations=[cite("soil_r0"), cite("soil_r_formula")]),
        ],
        sections=[
            DocSection(code="АР", title="Архитектурные решения", checklist=["планы этажей", "фасады", "экспликация"]),
            DocSection(code="КР", title="Конструктивные решения", checklist=["сбор нагрузок", "фундаменты", "каркас"]),
            DocSection(code="СМ", title="Смета на строительство", checklist=["сводный сметный расчёт"]),
        ],
        assumptions=["Подвала нет", "Кровля плоская, уклон ≤ 12°"],
    )


def sample_design(cache_dir: str | Path = "runs/ch12"):
    """(spec, architecture, structure, loads, estimate) эталонного проекта.
    Берёт JSON, сохранённые лабой 12.2, а если их нет — заново запускает агентов (это детерминированно)."""
    from bimai.schemas import ArchitecturalDesign, Estimate, LoadReport, StructuralDesign
    d = Path(cache_dir)
    names = {"spec": ProjectSpec, "architecture": ArchitecturalDesign, "structure": StructuralDesign,
             "loads": LoadReport, "estimate": Estimate}
    if all((d / f"{n}.json").exists() for n in names):
        return tuple(m.model_validate_json((d / f"{n}.json").read_text(encoding="utf-8")) for n, m in names.items())
    from .orchestrator import Orchestrator
    st = Orchestrator().run(sample_spec())
    return st.spec, st.architecture, st.structure, st.loads, st.estimate
