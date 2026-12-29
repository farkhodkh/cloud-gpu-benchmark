"""Контракты данных сквозного проекта NormaBIM.

Каждый этап конвейера принимает и отдаёт только эти модели:

    текст пользователя
      → ProjectRequest      (гл. 09, NLP-разбор запроса)
      → ProjectSpec         (гл. 06–08, RAG + LLM: требования норм со ссылками)
      → ArchitecturalDesign (гл. 12, агент-архитектор)
      → StructuralDesign    (гл. 12, агент-конструктор)
      → LoadReport          (гл. 12, агент-расчётчик: нагрузки и фундамент)
      → Estimate            (гл. 12, агент-сметчик)
      → list[BIMCommand]    (гл. 13, обобщённый BIM-интерфейс → Revit на шаге 2)

Все размеры — в метрах, нагрузки — в кПа (кН/м²) или кН/м, деньги — в рублях.
"""
from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

# ---------------------------------------------------------------- корпус норм


class NormClause(BaseModel):
    """Один пункт нормативного документа (гл. 03)."""

    doc_id: str = Field(description="код документа, например 'UN-02'")
    doc_title: str
    section: str = Field(description="заголовок раздела, например '5 Нагрузки на перекрытия'")
    clause_id: str = Field(description="номер пункта, например '5.2'")
    text: str = Field(description="текст пункта вместе с таблицами в markdown")
    edition: str = ""
    based_on: str = ""


class Chunk(BaseModel):
    """Фрагмент для индексации (гл. 04). Может состоять из одного или нескольких пунктов."""

    chunk_id: str
    doc_id: str
    clause_ids: list[str]
    text: str
    meta: dict[str, Any] = Field(default_factory=dict)


class Hit(BaseModel):
    """Результат поиска (гл. 05–06)."""

    chunk: Chunk
    score: float
    source: Literal["dense", "bm25", "hybrid", "rerank"] = "dense"


class Citation(BaseModel):
    doc_id: str
    clause_id: str
    quote: str = Field("", description="короткая цитата из пункта, подтверждающая утверждение")


# ---------------------------------------------------------------- запрос пользователя


class BuildingType(StrEnum):
    residential = "residential"          # многоквартирный жилой дом
    private_house = "private_house"      # индивидуальный жилой дом
    office = "office"
    school = "school"
    warehouse = "warehouse"


class StructuralSystem(StrEnum):
    monolithic_frame = "monolithic_frame"    # монолитный ж/б каркас
    brick_walls = "brick_walls"              # несущие кирпичные стены
    precast_panels = "precast_panels"        # сборные панели
    steel_frame = "steel_frame"


class Site(BaseModel):
    city: str | None = None
    snow_district: Literal["I", "II", "III", "IV", "V", "VI", "VII", "VIII"] | None = None
    wind_district: Literal["Ia", "I", "II", "III", "IV", "V", "VI", "VII"] | None = None
    soil: Literal["sand", "sandy_loam", "loam", "clay"] | None = None
    frost_depth_m: float | None = None


class ProjectRequest(BaseModel):
    """Структурированный запрос (гл. 09). Пустые поля — то, что надо уточнить у пользователя."""

    raw_text: str
    building_type: BuildingType | None = None
    floors: int | None = Field(None, ge=1, le=100)
    floor_height_m: float | None = Field(None, gt=2.0, lt=8.0)
    length_m: float | None = Field(None, gt=0)
    width_m: float | None = Field(None, gt=0)
    total_area_m2: float | None = Field(None, gt=0)
    apartments: int | None = Field(None, ge=0)
    structural_system: StructuralSystem | None = None
    has_basement: bool | None = None
    site: Site = Field(default_factory=Site)
    missing: list[str] = Field(default_factory=list, description="имена обязательных полей без значения")


# ---------------------------------------------------------------- спецификация проекта


class Requirement(BaseModel):
    """Требование нормы, применённое к проекту (гл. 06–08)."""

    topic: str = Field(description="например 'снеговая нагрузка', 'высота этажа', 'лифты'")
    statement: str
    value: float | None = None
    unit: str | None = None
    citations: list[Citation] = Field(default_factory=list)


class DocSection(BaseModel):
    """Раздел проектной документации (АР, КР, ...) и что в нём должно быть."""

    code: Literal["ПЗ", "ПЗУ", "АР", "КР", "ИОС", "ПОС", "ПБ", "ОДИ", "ЭЭ", "СМ"]
    title: str
    checklist: list[str] = Field(default_factory=list)


class ProjectSpec(BaseModel):
    """Ответ LLM: основа для запуска агентов."""

    request: ProjectRequest
    requirements: list[Requirement]
    sections: list[DocSection] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------- результаты агентов


class Point(BaseModel):
    x: float
    y: float


class Level(BaseModel):
    name: str
    elevation_m: float
    height_m: float


class Grid(BaseModel):
    """Разбивочные оси: координаты по X (оси 1, 2, ...) и по Y (оси А, Б, ...)."""

    x_m: list[float]
    y_m: list[float]


class Wall(BaseModel):
    id: str
    level: str
    start: Point
    end: Point
    thickness_m: float
    kind: Literal["exterior", "interior", "partition"] = "exterior"
    load_bearing: bool = True


class Opening(BaseModel):
    id: str
    wall_id: str
    kind: Literal["door", "window"]
    offset_m: float = Field(description="расстояние от начала стены до начала проёма")
    width_m: float
    height_m: float
    sill_m: float = 0.0


class Room(BaseModel):
    id: str
    level: str
    name: str
    polygon: list[Point]
    area_m2: float


class ArchitecturalDesign(BaseModel):
    levels: list[Level]
    grid: Grid
    walls: list[Wall]
    openings: list[Opening] = Field(default_factory=list)
    rooms: list[Room] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class Column(BaseModel):
    id: str
    level: str
    at: Point
    section_m: tuple[float, float]


class Slab(BaseModel):
    id: str
    level: str
    thickness_m: float
    concrete: str = "B25"


class Foundation(BaseModel):
    id: str
    kind: Literal["strip", "pad", "slab", "pile"]
    depth_m: float
    width_m: float = Field(description="ширина подошвы ленты/стороны столбчатого фундамента/толщина плиты")
    under: str = Field(description="id стены или колонны, '*' — плита под всем зданием")


class StructuralDesign(BaseModel):
    system: StructuralSystem
    columns: list[Column] = Field(default_factory=list)
    slabs: list[Slab] = Field(default_factory=list)
    foundations: list[Foundation] = Field(default_factory=list)
    materials: dict[str, str] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


class LoadItem(BaseModel):
    name: str
    kind: Literal["dead", "live", "snow", "wind"]
    normative_kpa: float
    gamma_f: float
    design_kpa: float
    citation: Citation | None = None


class FoundationCheck(BaseModel):
    foundation_id: str
    design_load_kn: float = Field(description="расчётная нагрузка на фундамент (кН на погонный метр ленты или на столб)")
    base_area_m2: float = Field(description="площадь подошвы (на 1 м ленты или на столб)")
    pressure_kpa: float
    soil_resistance_kpa: float = Field(description="расчётное сопротивление грунта R")
    utilization: float = Field(description="pressure / R; ≤ 1.0 — проверка пройдена")
    ok: bool


class LoadReport(BaseModel):
    items: list[LoadItem]
    foundation_checks: list[FoundationCheck]
    notes: list[str] = Field(default_factory=list)


class EstimateLine(BaseModel):
    code: str = Field(description="код укрупнённой расценки из учебного справочника")
    name: str
    unit: str
    qty: float
    unit_price_rub: float
    total_rub: float


class Estimate(BaseModel):
    lines: list[EstimateLine]
    direct_costs_rub: float
    overhead_rub: float
    profit_rub: float
    vat_rub: float
    total_rub: float
    price_level: str = Field(description="уровень цен, например 'учебный, 2026-Q4'")


# ---------------------------------------------------------------- обобщённый BIM-интерфейс


BIMOp = Literal[
    "create_level",
    "create_grid",
    "create_wall",
    "create_opening",
    "create_floor",
    "create_column",
    "create_foundation",
    "create_room",
    "set_parameter",
]


class BIMCommand(BaseModel):
    """Одна команда для BIM-движка (гл. 13). На шаге 2 её исполнит Revit-адаптер."""

    id: str = Field(description="стабильный id элемента: повтор команды не создаёт дубль")
    op: BIMOp
    params: dict[str, Any]
    depends_on: list[str] = Field(default_factory=list)


class DesignPackage(BaseModel):
    """Всё, что конвейер передаёт на шаг 2."""

    spec: ProjectSpec
    architecture: ArchitecturalDesign
    structure: StructuralDesign
    loads: LoadReport
    estimate: Estimate
    bim_commands: list[BIMCommand]
    trace_id: str = ""
