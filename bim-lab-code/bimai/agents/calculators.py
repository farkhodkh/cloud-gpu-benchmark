"""Агент-расчётчик и агент-сметчик (гл. 12).

LoadsAgent независимо от конструктора заново собирает нагрузки и проверяет КАЖДЫЙ фундамент с теми
размерами, которые записаны в StructuralDesign («конструктор подбирает — расчётчик проверяет»).
EstimatorAgent считает объёмы и смету. Оба агента полностью детерминированы; LLM им не нужна.
"""
from __future__ import annotations

import math
from typing import Any

from bimai.calc.estimate import Takeoff, make_estimate
from bimai.calc.foundation import check_footing
from bimai.calc.loads import LoadSet
from bimai.schemas import ArchitecturalDesign, Estimate, LoadReport, ProjectSpec, StructuralDesign

from .common import BuildingParams, building_loads, ground_column_loads, ground_wall_loads


class LoadsAgent:
    name = "loads"
    output_model = LoadReport

    def __init__(self, llm: Any = None):
        self.llm = llm            # не используется: расчёт только детерминированный
        self.details: dict[str, Any] = {}

    def run(self, spec: ProjectSpec, arch: ArchitecturalDesign, struct: StructuralDesign, *,
            overrides: dict[str, Any] | None = None) -> LoadReport:
        p = BuildingParams.from_spec(spec)
        t = max(s.thickness_m for s in struct.slabs)
        loads: LoadSet = building_loads(p, t)
        col_loads = ground_column_loads(p, arch, struct.columns, t, loads) if struct.columns else {}
        wall_loads = ground_wall_loads(p, arch, t, loads)
        self.details = {"loadset": loads, "column_loads": col_loads, "wall_loads": wall_loads, "checks": {}}
        checks = []
        for f in struct.foundations:
            if f.kind == "pad":
                ch = check_footing("pad", col_loads[f.under].total_kn, f.width_m, f.depth_m, p.soil)
            elif f.kind == "strip":
                ch = check_footing("strip", wall_loads[f.under].total_kn_per_m, f.width_m, f.depth_m, p.soil)
            elif f.kind == "slab":
                area = p.length_m * p.width_m
                if col_loads:
                    n = sum(c.total_kn for c in col_loads.values())
                else:
                    lengths = {w.id: math.hypot(w.end.x - w.start.x, w.end.y - w.start.y) for w in arch.walls}
                    n = sum(wl.total_kn_per_m * lengths[k] for k, wl in wall_loads.items())
                n += (loads.floor_dead_design + loads.live_main.design_kpa) * area
                ch = check_footing("slab", round(n, 2), min(p.length_m, p.width_m), f.depth_m, p.soil, area_m2=area)
            else:
                raise ValueError(f"тип фундамента {f.kind} не поддерживается учебным расчётом")
            self.details["checks"][f.id] = ch
            checks.append(ch.to_schema(f.id))
        n_bad = sum(not c.ok for c in checks)
        notes = [
            f"Перекрытие: {loads.floor_dead_design:g} кПа постоянная + {loads.live_main.design_kpa:g} кПа полезная (расч.)",
            f"Покрытие: {loads.roof_design:g} кПа (собственный вес + кровля + снег, расч.)",
            "Ветер учтён справочно: горизонтальная нагрузка в проверку основания по среднему давлению не входит",
            "Коэффициенты сочетаний ψ = 1 и без снижения полезной нагрузки (UN-02 п. 3.3, 5.4) — в запас",
            "Осадки не считались: UN-03 п. 7.2 допускает это в учебных расчётах при p ≤ R",
            f"Проверено фундаментов: {len(checks)}, не прошли: {n_bad}",
        ]
        return LoadReport(items=loads.items(), foundation_checks=checks, notes=notes)


class EstimatorAgent:
    name = "estimator"
    output_model = Estimate

    def __init__(self, llm: Any = None):
        self.llm = llm
        self.takeoff: Takeoff | None = None

    def run(self, spec: ProjectSpec, arch: ArchitecturalDesign, struct: StructuralDesign, *,
            overrides: dict[str, Any] | None = None) -> Estimate:
        est, self.takeoff = make_estimate(arch, struct)
        return est
