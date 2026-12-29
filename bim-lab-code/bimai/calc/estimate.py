"""Учебная смета по укрупнённым расценкам UN-08 (гл. 12).

Шаги: объёмы работ из проектных моделей → строки по кодам УР → прямые затраты (ПЗ) →
накладные расходы НР = 12 % ПЗ → сметная прибыль СП = 8 % (ПЗ + НР) → НДС 22 % (ПЗ + НР + СП).
Суммы округляются до целых рублей (UN-08 п. 4.6). Объёмы — по правилам UN-08 разд. 6, с упрощениями
(котлован с вертикальными стенками и креплением, без откосов; проёмы в перекрытиях не моделируются).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal

from bimai.schemas import ArchitecturalDesign, Estimate, EstimateLine, StructuralDesign, Wall

from . import norms_tables as T

# учебные допущения по геометрии фундаментов (в схеме Foundation нет высоты подошвы)
PAD_SOLE_H_M = 0.5        # высота подошвы столбчатого фундамента
STRIP_SOLE_H_M = 0.4      # высота подушки ленты
STRIP_WALL_T_M = 0.4      # толщина фундаментной стенки
WORK_MARGIN_M = 0.3       # рабочий зазор котлована с каждой стороны
PREP_OVERHANG_M = 0.1     # выступ подготовки за грань фундамента


def _len(w: Wall) -> float:
    return math.hypot(w.end.x - w.start.x, w.end.y - w.start.y)


def _rub(x: float) -> float:
    """UN-08 п. 4.6: промежуточные и итоговые суммы округляют до целых рублей (половину — вверх)."""
    return float(Decimal(repr(x)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def estimate_from_quantities(qty: dict[str, float], price_level: str = T.PRICE_LEVEL) -> Estimate:
    lines = []
    for code, q in qty.items():
        if q <= 0:
            continue
        name, unit, price = T.PRICES[code]
        q = round(q, 2)
        lines.append(EstimateLine(code=code, name=name, unit=unit, qty=q, unit_price_rub=price,
                                  total_rub=_rub(q * price)))
    direct = _rub(sum(ln.total_rub for ln in lines))                 # UN-08 п. 4.1
    overhead = _rub(direct * T.OVERHEAD_RATE)                        # п. 4.2
    profit = _rub((direct + overhead) * T.PROFIT_RATE)               # п. 4.3
    vat = _rub((direct + overhead + profit) * T.VAT_RATE)            # п. 4.4
    return Estimate(lines=lines, direct_costs_rub=direct, overhead_rub=overhead, profit_rub=profit,
                    vat_rub=vat, total_rub=_rub(direct + overhead + profit + vat), price_level=price_level)


@dataclass
class Takeoff:
    """Ведомость объёмов: код → количество, плюс пояснения, как посчитано."""

    qty: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def add(self, code: str, q: float, note: str = "") -> None:
        self.qty[code] = self.qty.get(code, 0.0) + q
        if note:
            self.notes.append(f"{code}: {note}")


def takeoff(arch: ArchitecturalDesign, struct: StructuralDesign) -> Takeoff:
    """Объёмы работ по моделям архитектора и конструктора."""
    t = Takeoff()
    level_h = {lv.name: lv.height_m for lv in arch.levels}
    slab_t = max((s.thickness_m for s in struct.slabs), default=0.2)
    xs = [p for w in arch.walls if w.kind == "exterior" for p in (w.start.x, w.end.x)]
    ys = [p for w in arch.walls if w.kind == "exterior" for p in (w.start.y, w.end.y)]
    length, width = max(xs) - min(xs), max(ys) - min(ys)
    footprint = length * width
    perimeter = 2 * (length + width)

    # --- фундаменты
    cols = {c.id: c for c in struct.columns}
    walls = {w.id: w for w in arch.walls}
    exc = conc = prep = 0.0
    code_by_kind = {"strip": "УР-02-002", "slab": "УР-02-003", "pad": "УР-02-004"}
    for f in struct.foundations:
        b, d = f.width_m, f.depth_m
        if f.kind == "pad":
            col_a = cols[f.under].section_m[0] if f.under in cols else 0.4
            v = b * b * PAD_SOLE_H_M + (col_a + 0.2) ** 2 * max(d - PAD_SOLE_H_M, 0)
            exc += (b + 2 * WORK_MARGIN_M) ** 2 * d
            prep += (b + 2 * PREP_OVERHANG_M) ** 2 * T.CONCRETE_PREP_M
        elif f.kind == "strip":
            lw = _len(walls[f.under])
            v = lw * (b * STRIP_SOLE_H_M + STRIP_WALL_T_M * max(d - STRIP_SOLE_H_M, 0))
            exc += lw * (b + 2 * WORK_MARGIN_M) * d
            prep += lw * (b + 2 * PREP_OVERHANG_M) * T.CONCRETE_PREP_M
        elif f.kind == "slab":
            v = footprint * b                     # для плиты width_m — толщина
            exc += (length + 2 * WORK_MARGIN_M) * (width + 2 * WORK_MARGIN_M) * d
            prep += (length + 2 * PREP_OVERHANG_M) * (width + 2 * PREP_OVERHANG_M) * T.CONCRETE_PREP_M
        else:
            raise ValueError(f"тип фундамента {f.kind} не поддерживается учебной сметой")
        conc += v
        t.add(code_by_kind[f.kind], v)
    t.add("УР-01-001", exc, f"котлован с зазором {WORK_MARGIN_M} м: {exc:.1f} м³")
    t.add("УР-02-001", prep, f"подготовка {T.CONCRETE_PREP_M} м с выступом {PREP_OVERHANG_M} м: {prep:.1f} м³")
    t.add("УР-01-002", max(exc - conc - prep, 0), "засыпка = котлован − фундаменты − подготовка")

    # --- каркас
    for c in struct.columns:
        h = level_h.get(c.level, 3.0) - slab_t
        t.add("УР-03-001", c.section_m[0] * c.section_m[1] * h)
    for s in struct.slabs:
        t.add("УР-03-002", footprint * s.thickness_m)
    t.notes.append(f"перекрытия: {len(struct.slabs)} × {footprint:g} м² × h (без вычета проёмов)")

    # --- стены, проёмы
    op_by_wall: dict[str, list] = {}
    for o in arch.openings:
        op_by_wall.setdefault(o.wall_id, []).append(o)
    win_area = 0.0
    doors = 0
    for w in arch.walls:
        h = level_h.get(w.level, 3.0) - slab_t
        ops = op_by_wall.get(w.id, [])
        op_area = sum(o.width_m * o.height_m for o in ops)
        win_area += sum(o.width_m * o.height_m for o in ops if o.kind == "window")
        doors += sum(1 for o in ops if o.kind == "door")
        net = _len(w) * h - op_area
        if w.kind == "exterior" or w.load_bearing:
            t.add("УР-04-001", net * w.thickness_m)
        else:
            t.add("УР-04-002", net)
    n_levels = len({w.level for w in arch.walls})
    facade = perimeter * n_levels * (level_h.get(arch.levels[0].name, 3.0)) - win_area
    t.add("УР-05-001", facade, f"фасад {perimeter:g} м × {n_levels} эт. − окна {win_area:.1f} м²")
    t.add("УР-06-001", win_area)
    t.add("УР-06-002", doors)
    t.add("УР-07-001", footprint)
    return t


def make_estimate(arch: ArchitecturalDesign, struct: StructuralDesign) -> tuple[Estimate, Takeoff]:
    tk = takeoff(arch, struct)
    order = list(T.PRICES)
    qty = {c: tk.qty[c] for c in order if c in tk.qty}
    return estimate_from_quantities(qty), tk
