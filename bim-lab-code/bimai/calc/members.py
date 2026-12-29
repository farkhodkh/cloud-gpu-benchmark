"""Проверки элементов «в первом приближении» (гл. 12): толщина плиты, изгиб плиты, сжатие колонны.

Это оценочные формулы сопромата, а не полный расчёт по СП 63: они нужны агенту-конструктору, чтобы
назначить размеры, которые потом проверит инженер в расчётной программе (ЛИРА, SCAD, ETABS, Robot).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from . import norms_tables as T


def slab_thickness(span_m: float) -> float:
    """UN-04 п. 5.1: h ≥ 0.16 м и h ≥ L/30; округляем вверх до 1 см."""
    h = max(T.SLAB_MIN_THICKNESS_M, span_m / T.SLAB_SPAN_RATIO)
    return math.ceil(round(h * 100, 6)) / 100


def column_section(floors: int) -> float:
    """UN-04 п. 5.3: минимум 0.3×0.3 м, учебно 0.4×0.4 при числе этажей > 5."""
    return T.COLUMN_SECTION_TALL_M if floors > T.COLUMN_TALL_FLOORS else T.COLUMN_MIN_SECTION_M


@dataclass
class SlabBending:
    q_kpa: float
    span_m: float
    m_knm_per_m: float      # M = qL²/8 на полосу шириной 1 м
    h0_m: float             # рабочая высота = h − защитный слой − половина стержня (12 мм)
    alpha_m: float          # αm = M / (Rb·b·h0²); ≤ 0.39 — сжатая зона бетона не переармирована
    as_cm2_per_m: float     # As ≈ M / (Rs·0.9·h0)
    ok: bool


def slab_bending(q_kpa: float, span_m: float, thickness_m: float, concrete: str = "B25",
                 rebar: str = "A500") -> SlabBending:
    """Однопролётная полоса 1 м, шарнирное опирание: M = qL²/8 (запас: неразрезность снижает пролётный момент)."""
    m = q_kpa * span_m ** 2 / 8                       # кН·м на 1 м ширины
    h0 = thickness_m - T.COVER_M["slab"] - 0.006
    rb = T.CONCRETE_RB_MPA[concrete] * 1000           # МПа → кПа
    rs = T.REBAR_RS_MPA[rebar] * 1000
    alpha = m / (rb * 1.0 * h0 ** 2)
    a_s = m / (rs * 0.9 * h0) * 1e4                   # м² → см²
    return SlabBending(q_kpa, span_m, round(m, 2), round(h0, 3), round(alpha, 3), round(a_s, 2), alpha <= 0.39)


@dataclass
class ColumnStress:
    n_kn: float
    area_m2: float
    sigma_mpa: float        # σ = N / A
    rb_mpa: float
    utilization: float


def column_stress(n_kn: float, section_m: float, concrete: str = "B25") -> ColumnStress:
    """σ = N/A против Rb — грубая оценка без арматуры, гибкости и эксцентриситета."""
    a = section_m * section_m
    sigma = n_kn / a / 1000                            # кПа → МПа
    rb = T.CONCRETE_RB_MPA[concrete]
    return ColumnStress(n_kn, a, round(sigma, 2), rb, round(sigma / rb, 3))
