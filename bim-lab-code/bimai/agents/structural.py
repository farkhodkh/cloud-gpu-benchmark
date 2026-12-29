"""Агент-конструктор (гл. 12): ArchitecturalDesign → StructuralDesign.

Шаги: толщина плит по пролёту → колонны в узлах сетки осей (каркас) → нагрузки на колонны/стены →
подбор фундаментов в нескольких вариантах (отдельные/ленточные и плита) → выбор варианта.
Все размеры подбирают функции bimai.calc. LLM может только выбрать вариант среди прошедших проверку.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from bimai.calc import norms_tables as T
from bimai.calc.foundation import FootingCheck, check_footing, footprints_overlap, size_footing
from bimai.calc.members import column_section, column_stress, slab_bending, slab_thickness
from bimai.interfaces import LLMClient
from bimai.schemas import ArchitecturalDesign, Column, Foundation, Point, ProjectSpec, Slab, StructuralDesign, StructuralSystem

from .common import (BuildingParams, axis_x_name, axis_y_name, building_loads, floor_levels, ground_column_loads,
                     ground_wall_loads)
from .loop import Choice, choose_option


def raft_thickness(floors: int) -> float:
    """Учебная эвристика (не норма): толщина фундаментной плиты ≈ 0.06 м на этаж, не менее 0.3 м, шаг 0.1 м."""
    return max(0.3, math.ceil(round(0.06 * floors * 10, 6)) / 10)


@dataclass
class FoundationVariant:
    kind: str
    foundations: list[Foundation]
    checks: dict[str, FootingCheck]
    ok: bool
    summary: str
    problems: list[str] = field(default_factory=list)


class StructuralAgent:
    name = "structural"
    output_model = StructuralDesign

    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm
        self.details: dict[str, Any] = {}

    def run(self, spec: ProjectSpec, arch: ArchitecturalDesign, *,
            overrides: dict[str, Any] | None = None) -> StructuralDesign:
        p = BuildingParams.from_spec(spec)
        ov = overrides or {}
        levels = floor_levels(arch)
        xs, ys = arch.grid.x_m, arch.grid.y_m
        spans = [b - a for a, b in zip(xs, xs[1:])] + [b - a for a, b in zip(ys, ys[1:])]
        span = max(spans)
        t = slab_thickness(span)
        notes = [f"UN-04 п. 5.1: плита h = max(0.16; L/30 = {span:g}/30 = {span / 30:.3f}) → {t:.2f} м"]
        slabs = [Slab(id=f"S-{lv.name}", level=lv.name, thickness_m=t, concrete="B25") for lv in arch.levels[1:]]
        notes.append("Плита пола 1-го этажа — по грунту, нагрузку передаёт на грунт напрямую (в колонны не входит)")

        frame = p.system != StructuralSystem.brick_walls
        columns: list[Column] = []
        if frame:
            a = column_section(p.floors)
            notes.append(f"UN-04 п. 5.3: колонны {a:g}×{a:g} м (этажей {p.floors})")
            for lv in levels:
                for i, x in enumerate(xs):
                    for j, y in enumerate(ys):
                        columns.append(Column(id=f"C-{lv}-{axis_x_name(i)}{axis_y_name(j)}", level=lv,
                                              at=Point(x=x, y=y), section_m=(a, a)))

        loads = building_loads(p, t)
        q_floor = loads.floor_dead_design + max(loads.live_main.design_kpa,
                                                loads.live_corridor.design_kpa if loads.live_corridor else 0)
        sb = slab_bending(q_floor, span, t)
        notes.append(f"Изгиб плиты (оценка): q = {q_floor:.2f} кПа, M = qL²/8 = {sb.m_knm_per_m} кН·м/м, "
                     f"αm = {sb.alpha_m} {'≤' if sb.ok else '>'} 0.39, As ≈ {sb.as_cm2_per_m} см²/м (A500)")

        d = p.footing_depth_m
        notes.append(f"UN-03 п. 4.1–4.2: глубина заложения d = {d:g} м ({T.SOIL_NAMES_RU[p.soil]}, "
                     f"промерзание {p.frost_depth_m:g} м)")
        materials = {"concrete_frame": "B25", "concrete_foundation": "B20", "rebar": "A500"}

        if frame:
            col_loads = ground_column_loads(p, arch, columns, t, loads)
            nmax_id = max(col_loads, key=lambda k: col_loads[k].total_kn)
            cls = "B25"
            cs = column_stress(col_loads[nmax_id].total_kn, columns[0].section_m[0], cls)
            for nxt in ("B30", "B35", "B40"):
                if cs.utilization <= 1.0:
                    break
                cls = nxt
                cs = column_stress(col_loads[nmax_id].total_kn, columns[0].section_m[0], cls)
            materials["concrete_columns"] = cls
            notes.append(f"Колонна {nmax_id}: σ = N/A = {cs.n_kn:.0f} кН / {cs.area_m2:g} м² = {cs.sigma_mpa} МПа, "
                         f"Rb({cls}) = {cs.rb_mpa} МПа, σ/Rb = {cs.utilization} (без учёта арматуры — оценка)")
            variants = [self._pads(p, col_loads, d), self._raft(p, arch, sum(c.total_kn for c in col_loads.values()), loads, d)]
            self.details["column_loads"] = col_loads
        else:
            wall_loads = ground_wall_loads(p, arch, t, loads)
            lengths = {w.id: math.hypot(w.end.x - w.start.x, w.end.y - w.start.y) for w in arch.walls}
            total = sum(wl.total_kn_per_m * lengths[k] for k, wl in wall_loads.items())
            variants = [self._strips(p, arch, wall_loads, d), self._raft(p, arch, total, loads, d)]
            self.details["wall_loads"] = wall_loads
        self.details["variants"] = variants
        self.details["slab_bending"] = sb

        passing = [v for v in variants if v.ok]
        if not passing:
            raise ValueError("ни один вариант фундамента не прошёл проверку: " + "; ".join(v.summary for v in variants))
        if "foundation" in ov:
            choice = Choice(ov["foundation"], "указано человеком", "override")
        else:
            choice = choose_option(self.llm, "Выбери тип фундамента среди вариантов, прошедших проверку p ≤ R.",
                                   {v.kind: v.summary for v in passing}, passing[0].kind)
        chosen = next((v for v in variants if v.kind == choice.option), None)
        if chosen is None or not chosen.ok:
            raise ValueError(f"вариант фундамента '{choice.option}' недоступен или не прошёл проверку")
        self.details["choice"] = choice
        for v in variants:
            notes.append(f"Вариант «{v.kind}»: {v.summary}" + (f"; проблемы: {'; '.join(v.problems)}" if v.problems else ""))
        notes.append(f"Принят фундамент «{chosen.kind}» ({choice.source}: {choice.reason})")
        return StructuralDesign(system=p.system, columns=columns, slabs=slabs, foundations=chosen.foundations,
                                materials=materials, notes=notes)

    # ---------------------------------------------------------------- варианты фундаментов
    @staticmethod
    def _pads(p: BuildingParams, col_loads: dict, d: float) -> FoundationVariant:
        checks = {cid: size_footing("pad", cl.total_kn, p.soil, d) for cid, cl in col_loads.items()}
        found = [Foundation(id=f"F-{cid}", kind="pad", depth_m=d, width_m=ch.b_m, under=cid) for cid, ch in checks.items()]
        overlaps = footprints_overlap([(cid, cl.x, cl.y) for cid, cl in col_loads.items()],
                                      {cid: ch.b_m for cid, ch in checks.items()})
        problems = []
        if not all(c.ok for c in checks.values()):
            problems.append("не все подошвы проходят p ≤ R при b ≤ 6 м")
        if overlaps:
            problems.append(f"пересекаются подошвы {len(overlaps)} пар, например {overlaps[0][0]} и {overlaps[0][1]}")
        bmax = max(c.b_m for c in checks.values())
        umax = max(c.utilization for c in checks.values())
        return FoundationVariant("pad", found, {f"F-{k}": v for k, v in checks.items()}, not problems,
                                 f"{len(found)} столбчатых, b до {bmax:g} м, max p/R = {umax:.3f}", problems)

    @staticmethod
    def _strips(p: BuildingParams, arch: ArchitecturalDesign, wall_loads: dict, d: float) -> FoundationVariant:
        walls = {w.id: w for w in arch.walls}
        checks = {wid: size_footing("strip", wl.total_kn_per_m, p.soil, d, b_min=max(0.6, walls[wid].thickness_m))
                  for wid, wl in wall_loads.items()}
        found = [Foundation(id=f"F-{wid}", kind="strip", depth_m=d, width_m=ch.b_m, under=wid) for wid, ch in checks.items()]
        problems = []
        if not all(c.ok for c in checks.values()):
            problems.append("не все ленты проходят p ≤ R")
        # параллельные продольные ленты не должны пересекаться
        long_ = sorted([(walls[w].start.y, w) for w in checks if abs(walls[w].start.y - walls[w].end.y) < 1e-6])
        for (y1, w1), (y2, w2) in zip(long_, long_[1:]):
            if y2 - y1 < (checks[w1].b_m + checks[w2].b_m) / 2:
                problems.append(f"пересекаются ленты {w1} и {w2}")
        umax = max(c.utilization for c in checks.values())
        return FoundationVariant("strip", found, {f"F-{k}": v for k, v in checks.items()}, not problems,
                                 f"{len(found)} лент, b до {max(c.b_m for c in checks.values()):g} м, max p/R = {umax:.3f}",
                                 problems)

    @staticmethod
    def _raft(p: BuildingParams, arch: ArchitecturalDesign, n_total: float, loads, d: float) -> FoundationVariant:
        area = p.length_m * p.width_m
        ground_floor = (loads.floor_dead_design + loads.live_main.design_kpa) * area   # пол 1-го этажа лежит на плите
        n = n_total + ground_floor
        h = raft_thickness(p.floors)
        b = min(p.length_m, p.width_m)
        ch = check_footing("slab", round(n, 2), b, d, p.soil, area_m2=area)
        f = Foundation(id="F-SLAB", kind="slab", depth_m=d, width_m=h, under="*")
        return FoundationVariant("slab", [f], {"F-SLAB": ch}, ch.ok,
                                 f"плита {p.length_m:g}×{p.width_m:g} м, h = {h:g} м (эвристика), p/R = {ch.utilization:.3f}",
                                 [] if ch.ok else ["p > R"])
