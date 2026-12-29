"""Фундаменты по учебному UN-03 (гл. 12): глубина заложения, расчётное сопротивление R,
среднее давление под подошвой p = (N + G_ф)/A и подбор ширины подошвы из условия p ≤ R.

Расчёт осадок не выполняется (UN-03 п. 7.2 разрешает это в учебных расчётах при p ≤ R).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from bimai.schemas import FoundationCheck

from . import norms_tables as T

Kind = Literal["pad", "strip", "slab"]


def min_depth(soil: str, frost_depth_m: float | None) -> float:
    """Минимальная глубина заложения: пучинистые грунты — не менее нормативной глубины промерзания
    (UN-03 п. 4.1), песок — не менее 0.5 м (п. 4.2). Меньше 0.5 м не принимаем никогда."""
    if soil in T.HEAVING_SOILS:
        if frost_depth_m is None:
            raise ValueError("для пучинистого грунта нужна нормативная глубина промерзания")
        return round(max(frost_depth_m, T.SAND_MIN_DEPTH_M), 2)
    return T.SAND_MIN_DEPTH_M


def soil_resistance(soil: str, b_m: float, d_m: float) -> float:
    """R = R0·(1 + 0.05·(b − 1))·(d + 2)/4 (UN-03 п. 5.2), формула действует при 0.5 ≤ d ≤ 2.5 м."""
    if not (T.R_D_MIN_M <= d_m <= T.R_D_MAX_M):
        raise ValueError(f"d = {d_m} м вне области учебной формулы [{T.R_D_MIN_M}; {T.R_D_MAX_M}] (UN-03 п. 5.3)")
    r0 = T.SOIL_R0_KPA[soil]
    return round(r0 * (1 + T.R_WIDTH_COEF * (b_m - 1)) * (d_m + 2) / 4, 2)


@dataclass
class FootingCheck:
    kind: Kind
    soil: str
    n_kn: float          # расчётная нагрузка: кН на столб / на 1 м ленты / на всю плиту
    b_m: float           # ширина подошвы (для плиты — меньшая сторона, входит в формулу R)
    d_m: float
    area_m2: float
    g_kn: float
    p_kpa: float
    r_kpa: float
    utilization: float
    ok: bool
    iterations: list[tuple[float, float, float]] = field(default_factory=list)   # (b, p, R)

    def to_schema(self, foundation_id: str) -> FoundationCheck:
        return FoundationCheck(foundation_id=foundation_id, design_load_kn=round(self.n_kn, 2),
                               base_area_m2=round(self.area_m2, 3), pressure_kpa=round(self.p_kpa, 2),
                               soil_resistance_kpa=round(self.r_kpa, 2),
                               utilization=round(self.utilization, 3), ok=self.ok)

    def explain(self) -> str:
        unit = {"pad": "кН", "strip": "кН/м", "slab": "кН"}[self.kind]
        area = {"pad": f"{self.b_m:g}² = {self.area_m2:g} м²", "strip": f"{self.b_m:g} × 1 = {self.area_m2:g} м²",
                "slab": f"{self.area_m2:g} м²"}[self.kind]
        r0 = T.SOIL_R0_KPA[self.soil]
        return "\n".join([
            f"N = {self.n_kn:.2f} {unit}; b = {self.b_m:g} м; d = {self.d_m:g} м; A = {area}",
            f"G_ф = 20 × {self.area_m2:g} × {self.d_m:g} = {self.g_kn:.2f} кН",
            f"p = (N + G_ф) / A = ({self.n_kn:.2f} + {self.g_kn:.2f}) / {self.area_m2:g} = {self.p_kpa:.2f} кПа",
            f"R = {r0:g} × (1 + 0.05 × ({self.b_m:g} − 1)) × ({self.d_m:g} + 2) / 4 = {self.r_kpa:.2f} кПа",
            f"p / R = {self.utilization:.3f} → {'OK' if self.ok else 'НЕ ПРОХОДИТ'}",
        ])


def check_footing(kind: Kind, n_kn: float, b_m: float, d_m: float, soil: str,
                  area_m2: float | None = None) -> FootingCheck:
    """Проверка p ≤ R (UN-03 п. 6.1–6.2). pad: A = b²; strip: A = b·1 м (п. 6.4); slab: A задаётся."""
    if kind == "pad":
        area = b_m * b_m
    elif kind == "strip":
        area = b_m * 1.0
    else:
        if area_m2 is None:
            raise ValueError("для плиты нужна площадь area_m2")
        area = area_m2
    g = T.FOUNDATION_SOIL_UNIT_WEIGHT * area * d_m
    p = (n_kn + g) / area
    r = soil_resistance(soil, b_m, d_m)
    u = p / r
    return FootingCheck(kind, soil, n_kn, b_m, d_m, round(area, 4), round(g, 2), round(p, 2), r,
                        round(u, 4), u <= 1.0)


def size_footing(kind: Literal["pad", "strip"], n_kn: float, soil: str, d_m: float, *,
                 b_min: float = 1.0, b_max: float = 6.0, step: float = 0.1) -> FootingCheck:
    """Подбор ширины подошвы: перебираем b с шагом step от b_min, пока p ≤ R.
    Возвращает первую подходящую ширину; если до b_max не подошло — последнюю проверку с ok=False."""
    iters: list[tuple[float, float, float]] = []
    n_steps = int(math.floor((b_max - b_min) / step + 1e-9))
    res: FootingCheck | None = None
    for k in range(n_steps + 1):
        b = round(b_min + k * step, 2)
        res = check_footing(kind, n_kn, b, d_m, soil)
        iters.append((b, res.p_kpa, res.r_kpa))
        if res.ok:
            break
    assert res is not None
    res.iterations = iters
    return res


def footprints_overlap(centers: list[tuple[str, float, float]], b_by_id: dict[str, float]) -> list[tuple[str, str]]:
    """Пары квадратных подошв, которые пересекаются (центр, сторона b). Признак того, что отдельные
    фундаменты не помещаются и нужна лента или плита (UN-03 п. 8.3)."""
    out = []
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            a, ax, ay = centers[i]
            c, cx, cy = centers[j]
            half = (b_by_id[a] + b_by_id[c]) / 2
            if abs(ax - cx) < half - 1e-9 and abs(ay - cy) < half - 1e-9:
                out.append((a, c))
    return out
