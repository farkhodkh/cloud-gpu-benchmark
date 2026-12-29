"""Агент-архитектор (гл. 12): ProjectSpec → ArchitecturalDesign.

Геометрию строит детерминированный код по правилам: прямоугольное пятно, оси с пролётами ≈ 6 м,
центральный коридор, квартиры между осями, окна на фасадах. LLM (если подключена) только выбирает
вариант планировки из перечня и пишет пояснение — координат она не задаёт.
"""
from __future__ import annotations

from typing import Any

from bimai.calc import norms_tables as T
from bimai.interfaces import LLMClient
from bimai.schemas import (ArchitecturalDesign, BuildingType, Grid, Level, Opening, Point, ProjectSpec, Room,
                           StructuralSystem, Wall)

from .common import BuildingParams
from .loop import Choice, choose_option

TARGET_SPAN_M = 6.0
CORRIDOR_M = 2.0           # между осями; в чистоте 2.0 − 0.2 = 1.8 м ≥ 1.4/1.6 м (UN-01 п. 6.3)
WINDOW = (1.5, 1.5, 0.9)   # ширина, высота, отметка низа (подоконник), м
DOOR = (0.9, 2.1)
ENTRANCE = (1.2, 2.1)

LAYOUTS = {
    "1room": "каждый шаг осей (≈6 м) — однокомнатная квартира",
    "1-2room": "соседние шаги объединяются в двухкомнатные квартиры, остаток — однокомнатные",
}


def make_grid(length: float, width: float, corridor: bool) -> Grid:
    nx = max(1, round(length / TARGET_SPAN_M))
    xs = [round(i * length / nx, 3) for i in range(nx + 1)]
    if corridor:
        side = (width - CORRIDOR_M) / 2
        ys = [0.0, round(side, 3), round(side + CORRIDOR_M, 3), width]
    else:
        ny = max(1, round(width / TARGET_SPAN_M))
        ys = [round(j * width / ny, 3) for j in range(ny + 1)]
    return Grid(x_m=xs, y_m=ys)


def group_bays(n_bays: int, core: int | None, mix: str) -> list[list[int]]:
    """Шаги осей → квартиры (списки номеров шагов). core — шаг лестнично-лифтового узла."""
    groups: list[list[int]] = []
    cur: list[int] = []
    for b in range(n_bays):
        if b == core:
            if cur:
                groups.append(cur)
            cur = []
            continue
        cur.append(b)
        if mix == "1room" or len(cur) == 2:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


class ArchitectAgent:
    name = "architect"
    output_model = ArchitecturalDesign

    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm
        self.last_choice: Choice | None = None

    def run(self, spec: ProjectSpec, *, overrides: dict[str, Any] | None = None) -> ArchitecturalDesign:
        p = BuildingParams.from_spec(spec)
        ov = overrides or {}
        if "apartment_mix" in ov:
            choice = Choice(ov["apartment_mix"], "указано человеком", "override")
        else:
            choice = choose_option(self.llm, "Выбери вариант квартирографии для этажа.", LAYOUTS, "1room",
                                   context=f"Здание {p.length_m}×{p.width_m} м, {p.floors} этажей, {p.building_type}.")
        if choice.option not in LAYOUTS:
            raise ValueError(f"неизвестный вариант планировки: {choice.option}")
        self.last_choice = choice
        return self.design(p, choice.option, notes_extra=[f"Квартирография: {choice.option} ({choice.source}: {choice.reason})"])

    # ---------------------------------------------------------------- детерминированная геометрия
    def design(self, p: BuildingParams, mix: str, notes_extra: list[str] | None = None) -> ArchitecturalDesign:
        L, W, h = p.length_m, p.width_m, p.floor_height_m
        corridor = p.building_type in (BuildingType.residential, BuildingType.office, BuildingType.school) and W >= 12
        grid = make_grid(L, W, corridor)
        xs, ys = grid.x_m, grid.y_m
        frame = p.system != StructuralSystem.brick_walls
        t_ext = 0.25 if frame else 0.38        # кладка заполнения каркаса / несущая кирпичная стена (UN-05)
        t_int = 0.20 if frame else 0.38
        levels = [Level(name=f"L{k + 1}", elevation_m=round(k * h, 3), height_m=h) for k in range(p.floors)]
        levels.append(Level(name="Кровля", elevation_m=round(p.floors * h, 3), height_m=0.0))

        n_bays = len(xs) - 1
        core = n_bays // 2 if corridor else None
        south = group_bays(n_bays, None, mix) if corridor else []
        north = group_bays(n_bays, core, mix) if corridor else []

        walls: list[Wall] = []
        openings: list[Opening] = []
        rooms: list[Room] = []
        for lv in levels[:-1]:
            n = lv.name
            P = Point
            walls += [
                Wall(id=f"W-{n}-S", level=n, start=P(x=0, y=0), end=P(x=L, y=0), thickness_m=t_ext, load_bearing=not frame),
                Wall(id=f"W-{n}-E", level=n, start=P(x=L, y=0), end=P(x=L, y=W), thickness_m=t_ext, load_bearing=False),
                Wall(id=f"W-{n}-N", level=n, start=P(x=L, y=W), end=P(x=0, y=W), thickness_m=t_ext, load_bearing=not frame),
                Wall(id=f"W-{n}-W", level=n, start=P(x=0, y=W), end=P(x=0, y=0), thickness_m=t_ext, load_bearing=False),
            ]
            # окна: по одному в каждом шаге продольных фасадов и в боковых полосах торцов
            for k in range(n_bays):
                xc = (xs[k] + xs[k + 1]) / 2
                openings.append(self._window(f"WIN-{n}-S-{k + 1}", f"W-{n}-S", xc))
                openings.append(self._window(f"WIN-{n}-N-{k + 1}", f"W-{n}-N", L - xc))
            bands = [(ys[0], ys[1]), (ys[2], ys[3])] if corridor else [(ys[j], ys[j + 1]) for j in range(len(ys) - 1)]
            for k, (y0, y1) in enumerate(bands):
                yc = (y0 + y1) / 2
                openings.append(self._window(f"WIN-{n}-E-{k + 1}", f"W-{n}-E", yc))
                openings.append(self._window(f"WIN-{n}-W-{k + 1}", f"W-{n}-W", W - yc))
            if not corridor:
                rooms.append(self._room(f"R-{n}-HALL", n, "Помещение", 0, L, 0, W, t_ext, t_ext, t_ext, t_ext))
                continue
            y1, y2 = ys[1], ys[2]
            walls += [
                Wall(id=f"W-{n}-C1", level=n, start=P(x=0, y=y1), end=P(x=L, y=y1), thickness_m=t_int,
                     kind="interior", load_bearing=not frame),
                Wall(id=f"W-{n}-C2", level=n, start=P(x=0, y=y2), end=P(x=L, y=y2), thickness_m=t_int,
                     kind="interior", load_bearing=not frame),
            ]
            if n == "L1":   # входная дверь в торце коридора
                openings.append(Opening(id=f"DR-{n}-ENTRY", wall_id=f"W-{n}-E", kind="door",
                                        offset_m=round(y1 + (y2 - y1 - ENTRANCE[0]) / 2, 3),
                                        width_m=ENTRANCE[0], height_m=ENTRANCE[1]))
            rooms.append(self._room(f"R-{n}-COR", n, "Коридор", 0, L, y1, y2, t_ext, t_ext, t_int, t_int))
            apt_no = 0
            for side, groups, (ya, yb), cwall in (("S", south, (0.0, y1), "C1"), ("N", north, (y2, W), "C2")):
                bounds = sorted({xs[g[0]] for g in groups} | {xs[g[-1] + 1] for g in groups})
                for xb in bounds:
                    if 0 < xb < L:
                        walls.append(Wall(id=f"W-{n}-{side}{xs.index(xb) + 1}", level=n, start=P(x=xb, y=ya),
                                          end=P(x=xb, y=yb), thickness_m=t_int, kind="interior", load_bearing=False))
                for g in groups:
                    apt_no += 1
                    x0, x1 = xs[g[0]], xs[g[-1] + 1]
                    k = len(g)
                    tl = t_ext if x0 == 0 else t_int
                    tr = t_ext if x1 == L else t_int
                    tb, tt = (t_ext, t_int) if side == "S" else (t_int, t_ext)
                    rooms.append(self._room(f"R-{n}-A{apt_no}", n, f"Кв. {n[1:]}.{apt_no} ({k}-комн.)",
                                            x0, x1, ya, yb, tl, tr, tb, tt))
                    openings.append(Opening(id=f"DR-{n}-A{apt_no}", wall_id=f"W-{n}-{cwall}", kind="door",
                                            offset_m=round(x0 + 0.6, 3), width_m=DOOR[0], height_m=DOOR[1]))
            if core is not None:
                x0, x1 = xs[core], xs[core + 1]
                rooms.append(self._room(f"R-{n}-CORE", n, "ЛЛУ (лестница, лифт)", x0, x1, y2, W,
                                        t_int, t_int, t_int, t_ext))
                openings.append(Opening(id=f"DR-{n}-CORE", wall_id=f"W-{n}-C2", kind="door",
                                        offset_m=round(x0 + 0.6, 3), width_m=1.2, height_m=DOOR[1]))

        notes = list(notes_extra or []) + p.assumptions + self._checks(p, rooms, corridor, xs, ys, t_int)
        return ArchitecturalDesign(levels=levels, grid=grid, walls=walls, openings=openings, rooms=rooms, notes=notes)

    @staticmethod
    def _window(oid: str, wall_id: str, center_along: float) -> Opening:
        w, h, sill = WINDOW
        return Opening(id=oid, wall_id=wall_id, kind="window", offset_m=round(center_along - w / 2, 3),
                       width_m=w, height_m=h, sill_m=sill)

    @staticmethod
    def _room(rid: str, level: str, name: str, x0: float, x1: float, y0: float, y1: float,
              tl: float, tr: float, tb: float, tt: float) -> Room:
        """Помещение в чистоте: прямоугольник между осями минус половины толщин стен."""
        a, b = x0 + tl / 2, x1 - tr / 2
        c, d = y0 + tb / 2, y1 - tt / 2
        poly = [Point(x=round(a, 3), y=round(c, 3)), Point(x=round(b, 3), y=round(c, 3)),
                Point(x=round(b, 3), y=round(d, 3)), Point(x=round(a, 3), y=round(d, 3))]
        return Room(id=rid, level=level, name=name, polygon=poly, area_m2=round((b - a) * (d - c), 2))

    @staticmethod
    def _checks(p: BuildingParams, rooms: list[Room], corridor: bool, xs: list[float], ys: list[float],
                t_int: float) -> list[str]:
        out = []
        top = (p.floors - 1) * p.floor_height_m
        lifts = 2 if top > T.LIFT_TWO_ABOVE_M else 1 if top > T.LIFT_ONE_ABOVE_M else 0
        out.append(f"UN-01 п. 6.1: отметка пола верхнего этажа {top:g} м → лифтов не менее {lifts}")
        out.append(f"UN-01 п. 5.2: высота этажа {p.floor_height_m:g} м ≥ {T.MIN_FLOOR_HEIGHT_M} м — "
                   + ("OK" if p.floor_height_m >= T.MIN_FLOOR_HEIGHT_M else "НЕ ВЫПОЛНЕНО"))
        if corridor:
            clear = ys[2] - ys[1] - t_int
            need = T.CORRIDOR_MIN_WIDTH_M[0] if p.length_m <= 40 else T.CORRIDOR_MIN_WIDTH_M[1]
            out.append(f"UN-01 п. 6.3: коридор в чистоте {clear:.2f} м при длине {p.length_m:g} м, нужно ≥ {need} м — "
                       + ("OK" if clear >= need else "НЕ ВЫПОЛНЕНО"))
        l1 = [r for r in rooms if r.level == "L1" and r.name.startswith("Кв.")]
        bad = [r.name for r in l1 if r.area_m2 < T.MIN_APARTMENT_AREA_M2[int(r.name.split("(")[1][0])]]
        out.append(f"UN-01 п. 4.1: площади квартир — {len(l1)} шт. на этаже, меньше минимума: {bad or 'нет'}")
        apt_area = sum(r.area_m2 for r in l1)
        out.append(f"UN-06 п. 4.1: площадь квартир на этаже {apt_area:.1f} м² "
                   + ("≤ 500 м² — допускается один эвакуационный выход (лестничная клетка)" if apt_area <= 500
                      else "> 500 м² — нужно не менее двух эвакуационных выходов"))
        # UN-06 п. 5.1: высоту здания определяют по отметке пола верхнего этажа
        out.append(f"UN-06 п. 5.1: высота здания (пол верхнего этажа) {top:g} м "
                   + ("> 28 м — нужны незадымляемые лестничные клетки" if top > 28 else "≤ 28 м — незадымляемые "
                      "лестничные клетки не требуются"))
        return out
