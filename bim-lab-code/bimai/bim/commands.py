"""Проектные модели → упорядоченный список BIMCommand (гл. 13).

Правила промежуточного языка команд:
- id команды = стабильный id элемента ("wall:W-L1-S"): повторная отправка не создаёт дубль (идемпотентность);
- depends_on — от чего зависит элемент (стена — от уровня, окно — от стены-основы);
- params — только простые типы JSON, длины в метрах; перевод в футы — забота адаптера (Revit);
- для каждой операции есть pydantic-модель параметров: ошибка ловится ДО отправки в BIM-движок.
"""
from __future__ import annotations

import heapq
import math
from typing import Literal

from pydantic import BaseModel, Field

from bimai.schemas import ArchitecturalDesign, BIMCommand, LoadReport, StructuralDesign

# ------------------------------------------------------------------ схемы параметров по операциям


class XY(BaseModel):
    x: float
    y: float


class LevelParams(BaseModel):
    name: str
    elevation_m: float
    height_m: float = Field(ge=0)


class GridParams(BaseModel):
    name: str
    start: XY
    end: XY


class WallParams(BaseModel):
    level: str
    start: XY
    end: XY
    thickness_m: float = Field(gt=0, le=1.0)
    height_m: float = Field(gt=0)
    kind: Literal["exterior", "interior", "partition"]
    load_bearing: bool


class OpeningParams(BaseModel):
    wall: str                       # id команды стены-основы
    kind: Literal["door", "window"]
    offset_m: float
    width_m: float = Field(gt=0)
    height_m: float = Field(gt=0)
    sill_m: float = Field(ge=0)


class FloorParams(BaseModel):
    level: str
    thickness_m: float = Field(gt=0)
    concrete: str
    boundary: list[XY] = Field(min_length=3)


class ColumnParams(BaseModel):
    level: str
    x: float
    y: float
    section_m: tuple[float, float]
    height_m: float = Field(gt=0)


class FoundationParams(BaseModel):
    kind: Literal["strip", "pad", "slab", "pile"]
    level: str
    depth_m: float = Field(gt=0)
    width_m: float = Field(gt=0)
    host: str                       # id команды колонны/стены или "*" для плиты
    at: XY | None = None
    boundary: list[XY] | None = None


class RoomParams(BaseModel):
    level: str
    name: str
    polygon: list[XY] = Field(min_length=3)
    area_m2: float = Field(gt=0)


class SetParameterParams(BaseModel):
    element: str                    # id команды элемента
    name: str
    value: float | int | str | bool


PARAM_MODELS: dict[str, type[BaseModel]] = {
    "create_level": LevelParams, "create_grid": GridParams, "create_wall": WallParams,
    "create_opening": OpeningParams, "create_floor": FloorParams, "create_column": ColumnParams,
    "create_foundation": FoundationParams, "create_room": RoomParams, "set_parameter": SetParameterParams,
}

# порядок операций при равных зависимостях (как удобно строить модель в Revit)
OP_RANK = {op: i for i, op in enumerate(["create_level", "create_grid", "create_foundation", "create_column",
                                         "create_wall", "create_floor", "create_opening", "create_room",
                                         "set_parameter"])}


def _xy(p) -> dict:
    return {"x": round(p.x, 4), "y": round(p.y, 4)}


def footprint(arch: ArchitecturalDesign) -> tuple[float, float, float, float]:
    xs = [v for w in arch.walls if w.kind == "exterior" for v in (w.start.x, w.end.x)]
    ys = [v for w in arch.walls if w.kind == "exterior" for v in (w.start.y, w.end.y)]
    return min(xs), min(ys), max(xs), max(ys)


def design_to_commands(arch: ArchitecturalDesign, struct: StructuralDesign,
                       loads: LoadReport | None = None, *, grid_overhang_m: float = 1.5) -> list[BIMCommand]:
    """Строит команды и возвращает их в порядке топологической сортировки."""
    cmds: list[BIMCommand] = []
    lv_h = {lv.name: lv.height_m for lv in arch.levels}
    floors = [lv.name for lv in arch.levels if lv.height_m > 0]
    for lv in arch.levels:
        cmds.append(BIMCommand(id=f"level:{lv.name}", op="create_level",
                               params={"name": lv.name, "elevation_m": lv.elevation_m, "height_m": lv.height_m}))
    x0, y0, x1, y1 = footprint(arch)
    o = grid_overhang_m
    from bimai.agents.common import axis_x_name, axis_y_name   # общее правило именования осей
    for i, x in enumerate(arch.grid.x_m):
        n = axis_x_name(i)
        cmds.append(BIMCommand(id=f"grid:{n}", op="create_grid",
                               params={"name": n, "start": {"x": x, "y": y0 - o}, "end": {"x": x, "y": y1 + o}}))
    for j, y in enumerate(arch.grid.y_m):
        n = axis_y_name(j)
        cmds.append(BIMCommand(id=f"grid:{n}", op="create_grid",
                               params={"name": n, "start": {"x": x0 - o, "y": y}, "end": {"x": x1 + o, "y": y}}))
    for w in arch.walls:
        cmds.append(BIMCommand(id=f"wall:{w.id}", op="create_wall", depends_on=[f"level:{w.level}"], params={
            "level": w.level, "start": _xy(w.start), "end": _xy(w.end), "thickness_m": w.thickness_m,
            "height_m": lv_h[w.level], "kind": w.kind, "load_bearing": w.load_bearing}))
    for op_ in arch.openings:
        cmds.append(BIMCommand(id=f"opening:{op_.id}", op="create_opening", depends_on=[f"wall:{op_.wall_id}"], params={
            "wall": f"wall:{op_.wall_id}", "kind": op_.kind, "offset_m": op_.offset_m, "width_m": op_.width_m,
            "height_m": op_.height_m, "sill_m": op_.sill_m}))
    boundary = [{"x": x0, "y": y0}, {"x": x1, "y": y0}, {"x": x1, "y": y1}, {"x": x0, "y": y1}]
    for s in struct.slabs:
        cmds.append(BIMCommand(id=f"floor:{s.id}", op="create_floor", depends_on=[f"level:{s.level}"], params={
            "level": s.level, "thickness_m": s.thickness_m, "concrete": s.concrete, "boundary": boundary}))
    for c in struct.columns:
        cmds.append(BIMCommand(id=f"column:{c.id}", op="create_column", depends_on=[f"level:{c.level}"], params={
            "level": c.level, "x": c.at.x, "y": c.at.y, "section_m": list(c.section_m), "height_m": lv_h[c.level]}))
    cols = {c.id: c for c in struct.columns}
    for f in struct.foundations:
        deps = [f"level:{floors[0]}"]
        params = {"kind": f.kind, "level": floors[0], "depth_m": f.depth_m, "width_m": f.width_m, "host": "*"}
        if f.under in cols:
            deps.append(f"column:{f.under}")
            params |= {"host": f"column:{f.under}", "at": _xy(cols[f.under].at)}
        elif f.under != "*":
            deps.append(f"wall:{f.under}")
            params["host"] = f"wall:{f.under}"
        else:
            params["boundary"] = boundary
        cmds.append(BIMCommand(id=f"foundation:{f.id}", op="create_foundation", depends_on=deps, params=params))
    ext_by_level: dict[str, list[str]] = {}
    for w in arch.walls:
        if w.kind == "exterior":
            ext_by_level.setdefault(w.level, []).append(f"wall:{w.id}")
    for r in arch.rooms:
        cmds.append(BIMCommand(id=f"room:{r.id}", op="create_room",
                               depends_on=[f"level:{r.level}", *ext_by_level.get(r.level, [])],
                               params={"level": r.level, "name": r.name, "polygon": [_xy(p) for p in r.polygon],
                                       "area_m2": r.area_m2}))
    for s in struct.slabs:
        cmds.append(BIMCommand(id=f"param:{s.id}:NB_Concrete", op="set_parameter", depends_on=[f"floor:{s.id}"],
                               params={"element": f"floor:{s.id}", "name": "NB_Concrete", "value": s.concrete}))
    if loads:
        for ch in loads.foundation_checks:
            cmds.append(BIMCommand(id=f"param:{ch.foundation_id}:NB_Utilization", op="set_parameter",
                                   depends_on=[f"foundation:{ch.foundation_id}"],
                                   params={"element": f"foundation:{ch.foundation_id}", "name": "NB_Utilization",
                                           "value": ch.utilization}))
    return topo_sort(cmds)


class CycleError(ValueError):
    pass


def topo_sort(cmds: list[BIMCommand]) -> list[BIMCommand]:
    """Алгоритм Кана: команда идёт после всех своих зависимостей. Среди готовых — по OP_RANK, затем
    по исходному порядку (сортировка устойчивая и детерминированная). Неизвестные зависимости пропускаются —
    их ловит validate.check_commands."""
    idx = {c.id: i for i, c in enumerate(cmds)}
    if len(idx) != len(cmds):
        raise ValueError("повторяющиеся id команд — сначала запустите validate.check_commands")
    indeg = {c.id: 0 for c in cmds}
    children: dict[str, list[str]] = {c.id: [] for c in cmds}
    for c in cmds:
        for d in set(c.depends_on):
            if d in idx:
                indeg[c.id] += 1
                children[d].append(c.id)
    by_id = {c.id: c for c in cmds}
    heap = [(OP_RANK[c.op], idx[c.id], c.id) for c in cmds if indeg[c.id] == 0]
    heapq.heapify(heap)
    out: list[BIMCommand] = []
    while heap:
        _, _, cid = heapq.heappop(heap)
        out.append(by_id[cid])
        for ch in children[cid]:
            indeg[ch] -= 1
            if indeg[ch] == 0:
                heapq.heappush(heap, (OP_RANK[by_id[ch].op], idx[ch], ch))
    if len(out) != len(by_id):
        stuck = sorted(k for k, v in indeg.items() if v > 0)
        raise CycleError(f"циклическая зависимость: {stuck[:5]}")
    return out


def wall_length(params: dict) -> float:
    s, e = params["start"], params["end"]
    return math.hypot(e["x"] - s["x"], e["y"] - s["y"])
