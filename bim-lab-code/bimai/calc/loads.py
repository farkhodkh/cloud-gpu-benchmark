"""Сбор нагрузок по учебному UN-02 (гл. 12): нормативные → расчётные (×γf), путь нагрузки
плита → колонна/стена → фундамент.

Все функции детерминированные: одинаковый вход — одинаковый выход, и всё покрыто тестами.
Агенты (bimai/agents) вызывают эти функции как инструменты; LLM чисел не придумывает.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from bimai.schemas import BuildingType, Grid, LoadItem

from . import norms_tables as T
from .citations import cite


def _r(x: float, n: int = 4) -> float:
    return round(x + 0.0, n)


# ------------------------------------------------------------------ отдельные нагрузки


def dead_item(name: str, normative_kpa: float, material: str, cite_key: str = "finishes") -> LoadItem:
    """Постоянная нагрузка. material — ключ GAMMA_F_DEAD: metal / concrete / factory / site_layers."""
    g = T.GAMMA_F_DEAD[material]
    return LoadItem(name=name, kind="dead", normative_kpa=_r(normative_kpa), gamma_f=g,
                    design_kpa=_r(normative_kpa * g), citation=cite(cite_key))


def live_gamma(normative_kpa: float) -> float:
    """UN-02 п. 5.3: γf = 1.3 при qn < 2.0 кПа, 1.2 при qn ≥ 2.0 кПа."""
    return T.GAMMA_F_LIVE_LOW if normative_kpa < T.LIVE_GAMMA_THRESHOLD_KPA else T.GAMMA_F_LIVE_HIGH


def live_item(use: str, name: str | None = None) -> LoadItem:
    qn = T.LIVE_KPA[use]
    g = live_gamma(qn)
    return LoadItem(name=name or f"Полезная: {use}", kind="live", normative_kpa=qn, gamma_f=g,
                    design_kpa=_r(qn * g), citation=cite("live"))


def snow_item(district: str) -> LoadItem:
    """S0 = ce·ct·μ·Sg (UN-02 п. 6.1–6.3), плоская кровля: S0 = Sg; расчётная = 1.4·S0."""
    s0 = T.SNOW_CE * T.SNOW_CT * T.SNOW_MU_FLAT * T.SNOW_SG_KPA[district]
    return LoadItem(name=f"Снег, район {district} (плоская кровля)", kind="snow", normative_kpa=_r(s0),
                    gamma_f=T.GAMMA_F_SNOW, design_kpa=_r(s0 * T.GAMMA_F_SNOW), citation=cite("snow_sg"))


def wind_item(district: str) -> LoadItem:
    """Нормативное ветровое давление w0 (без k(ze) и c — горизонтальная нагрузка, в проверку
    фундаментов на вертикальную нагрузку не входит)."""
    w0 = T.WIND_W0_KPA[district]
    return LoadItem(name=f"Ветер, район {district} (давление w0)", kind="wind", normative_kpa=w0,
                    gamma_f=T.GAMMA_F_WIND, design_kpa=_r(w0 * T.GAMMA_F_WIND), citation=cite("wind_w0"))


MAIN_USE = {
    BuildingType.residential: "apartment",
    BuildingType.private_house: "apartment",
    BuildingType.office: "office",
    BuildingType.school: "classroom",
    BuildingType.warehouse: "storage",
}


# ------------------------------------------------------------------ набор нагрузок здания


@dataclass
class LoadSet:
    """Нагрузки на 1 м² перекрытия и покрытия."""

    floor_dead: list[LoadItem]
    roof_dead: list[LoadItem]
    live_main: LoadItem
    live_corridor: LoadItem | None
    snow: LoadItem
    wind: LoadItem

    @property
    def floor_dead_design(self) -> float:
        return _r(sum(i.design_kpa for i in self.floor_dead))

    @property
    def roof_design(self) -> float:
        """Покрытие: собственный вес + кровля + снег."""
        return _r(sum(i.design_kpa for i in self.roof_dead) + self.snow.design_kpa)

    def items(self) -> list[LoadItem]:
        out = [*self.floor_dead, *self.roof_dead, self.live_main]
        if self.live_corridor:
            out.append(self.live_corridor)
        return out + [self.snow, self.wind]


def collect_loads(*, slab_thickness_m: float, building_type: BuildingType, snow_district: str,
                  wind_district: str) -> LoadSet:
    """Собирает нагрузки на перекрытие и покрытие по UN-02."""
    g_slab = slab_thickness_m * T.UNIT_WEIGHT_KN_M3["reinforced_concrete"]
    floor_dead = [
        dead_item(f"Плита перекрытия ж/б, h = {slab_thickness_m:.2f} м", g_slab, "concrete", "slab_self"),
        dead_item("Полы и стяжка (на площадке)", T.FLOOR_FINISH_KPA, "site_layers"),
        # γf перегородок в UN-02 не задан: учебно принимаем 1.2 (изделия заводского изготовления)
        dead_item("Перегородки (эквивалентная равномерная)", T.PARTITIONS_KPA, "factory"),
    ]
    roof_dead = [
        dead_item(f"Плита покрытия ж/б, h = {slab_thickness_m:.2f} м", g_slab, "concrete", "slab_self"),
        dead_item("Кровельный пирог (на площадке)", T.ROOF_PIE_KPA, "site_layers"),
    ]
    use = MAIN_USE[building_type]
    live_main = live_item(use, {"apartment": "Полезная: квартиры", "office": "Полезная: офисы",
                                "classroom": "Полезная: классы", "storage": "Полезная: склады"}[use])
    live_corr = live_item("corridor_res", "Полезная: коридоры и лестницы") if use == "apartment" else None
    return LoadSet(floor_dead, roof_dead, live_main, live_corr, snow_item(snow_district), wind_item(wind_district))


def masonry_wall_kn_per_m(thickness_m: float, height_m: float) -> tuple[float, float]:
    """Вес стены из кирпича на 1 м длины одного этажа: (нормативный, расчётный), кН/м.
    γf = 1.1, как для плотных материалов (в UN-02 табл. 4.1 явно названы бетон и ж/б; кладка — учебное допущение)."""
    qn = thickness_m * height_m * T.UNIT_WEIGHT_KN_M3["brick_masonry"]
    return _r(qn), _r(qn * T.GAMMA_F_DEAD["concrete"])


# ------------------------------------------------------------------ путь нагрузки: колонна


def tributary(coords: list[float], i: int) -> tuple[float, float]:
    """Грузовая полоса оси i: от середины предыдущего пролёта до середины следующего."""
    lo = coords[i] if i == 0 else (coords[i - 1] + coords[i]) / 2
    hi = coords[i] if i == len(coords) - 1 else (coords[i] + coords[i + 1]) / 2
    return lo, hi


def _overlap(a: tuple[float, float], b: tuple[float, float] | None) -> float:
    if b is None:
        return 0.0
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


@dataclass
class ColumnLoad:
    column_id: str
    x: float
    y: float
    trib_x: tuple[float, float]
    trib_y: tuple[float, float]
    area_m2: float
    corridor_area_m2: float
    floors_supported: int
    floor_dead_kn: float
    live_kn: float
    roof_kn: float
    self_kn: float
    wall_kn: float
    total_kn: float
    lines: list[str] = field(default_factory=list)

    def explain(self) -> str:
        return "\n".join(self.lines)


def column_load(column_id: str, ix: int, iy: int, grid: Grid, loads: LoadSet, *, floors_supported: int,
                n_levels: int, floor_height_m: float, slab_thickness_m: float, section_m: float,
                corridor_y: tuple[float, float] | None = None, ext_wall_kn_per_m: float = 0.0) -> ColumnLoad:
    """Расчётная продольная сила N у обреза фундамента (UN-02 п. 9.2).

    floors_supported — число междуэтажных перекрытий над фундаментом (плита по грунту 1-го этажа
    передаётся на грунт напрямую и в N не входит); покрытие считается отдельно.
    ext_wall_kn_per_m — расчётный вес наружной стены на 1 м длины одного этажа (для крайних колонн).
    """
    x, y = grid.x_m[ix], grid.y_m[iy]
    tx, ty = tributary(grid.x_m, ix), tributary(grid.y_m, iy)
    lx, ly = tx[1] - tx[0], ty[1] - ty[0]
    area = lx * ly
    corr = lx * _overlap(ty, corridor_y) if loads.live_corridor else 0.0
    main = area - corr
    q_dead = loads.floor_dead_design
    q_live, q_corr = loads.live_main.design_kpa, (loads.live_corridor.design_kpa if loads.live_corridor else 0.0)
    floor_dead_kn = q_dead * area * floors_supported
    live_kn = (q_live * main + q_corr * corr) * floors_supported
    roof_kn = loads.roof_design * area
    col_self = section_m * section_m * floor_height_m * T.UNIT_WEIGHT_KN_M3["reinforced_concrete"]
    self_kn = col_self * T.GAMMA_F_DEAD["concrete"] * n_levels
    edge_len = 0.0
    if ix in (0, len(grid.x_m) - 1):
        edge_len += ly
    if iy in (0, len(grid.y_m) - 1):
        edge_len += lx
    wall_kn = ext_wall_kn_per_m * edge_len * n_levels
    total = floor_dead_kn + live_kn + roof_kn + self_kn + wall_kn
    lines = [
        f"Колонна {column_id} (x = {x:g}, y = {y:g}): грузовая площадь {lx:g} × {ly:g} = {area:g} м²"
        + (f", из них коридор {corr:g} м²" if corr else ""),
        f"  перекрытия, пост.: {q_dead:g} кПа × {area:g} м² × {floors_supported} эт. = {floor_dead_kn:.2f} кН",
        f"  перекрытия, полезн.: ({q_live:g} × {main:g}"
        + (f" + {q_corr:g} × {corr:g}" if corr else "") + f") × {floors_supported} = {live_kn:.2f} кН",
        f"  покрытие + снег: {loads.roof_design:g} кПа × {area:g} м² = {roof_kn:.2f} кН",
        f"  собственный вес колонны: {section_m:g}² × {floor_height_m:g} × 25 × 1.1 × {n_levels} = {self_kn:.2f} кН",
    ]
    if wall_kn:
        lines.append(f"  наружные стены: {ext_wall_kn_per_m:g} кН/м × {edge_len:g} м × {n_levels} эт. = {wall_kn:.2f} кН")
    lines.append(f"  N = {total:.2f} кН")
    return ColumnLoad(column_id, x, y, tx, ty, _r(area), _r(corr), floors_supported, _r(floor_dead_kn, 2),
                      _r(live_kn, 2), _r(roof_kn, 2), _r(self_kn, 2), _r(wall_kn, 2), _r(total, 2), lines)


# ------------------------------------------------------------------ путь нагрузки: несущая стена


@dataclass
class WallStripLoad:
    wall_id: str
    trib_width_m: float
    slabs_kn_per_m: float
    roof_kn_per_m: float
    self_kn_per_m: float
    total_kn_per_m: float


def wall_strip_load(wall_id: str, trib_width_m: float, loads: LoadSet, *, floors_supported: int,
                    n_levels: int, wall_thickness_m: float, wall_height_m: float) -> WallStripLoad:
    """Нагрузка на 1 м ленточного фундамента под несущей стеной (UN-03 п. 6.4)."""
    q_floor = loads.floor_dead_design + loads.live_main.design_kpa
    slabs = q_floor * trib_width_m * floors_supported
    roof = loads.roof_design * trib_width_m
    _, wall_d = masonry_wall_kn_per_m(wall_thickness_m, wall_height_m)
    self_w = wall_d * n_levels
    return WallStripLoad(wall_id, trib_width_m, _r(slabs, 2), _r(roof, 2), _r(self_w, 2), _r(slabs + roof + self_w, 2))
