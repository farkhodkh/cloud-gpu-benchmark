"""Общие для агентов вещи (гл. 12): параметры здания из ProjectSpec и путь нагрузки по моделям."""
from __future__ import annotations

from dataclasses import dataclass, field

from bimai.calc import norms_tables as T
from bimai.calc.foundation import min_depth
from bimai.calc.loads import ColumnLoad, LoadSet, collect_loads, column_load, masonry_wall_kn_per_m, wall_strip_load
from bimai.schemas import ArchitecturalDesign, BuildingType, Column, ProjectSpec, StructuralSystem

# буквенные оси: русский алфавит без Ё, З, Й, О, Х, Ц, Ч, Щ, Ъ, Ы, Ь (правило СПДС)
AXIS_LETTERS = "АБВГДЕЖИКЛМНПРСТУФШЭЮЯ"


def axis_x_name(i: int) -> str:
    return str(i + 1)


def axis_y_name(j: int) -> str:
    return AXIS_LETTERS[j]


class AgentInputError(ValueError):
    """Во входной спецификации нет данных, без которых агент не может работать."""


@dataclass
class BuildingParams:
    length_m: float
    width_m: float
    floors: int
    floor_height_m: float
    building_type: BuildingType
    system: StructuralSystem
    soil: str
    snow_district: str
    wind_district: str
    frost_depth_m: float
    city: str | None
    assumptions: list[str] = field(default_factory=list)

    @property
    def footing_depth_m(self) -> float:
        return min_depth(self.soil, self.frost_depth_m)

    @classmethod
    def from_spec(cls, spec: ProjectSpec) -> BuildingParams:
        r = spec.request
        missing = [n for n, v in (("floors", r.floors), ("length_m", r.length_m), ("width_m", r.width_m)) if v is None]
        if missing:
            raise AgentInputError(f"в ProjectSpec не заданы обязательные поля: {missing}")
        asm: list[str] = []
        fh = r.floor_height_m
        if fh is None:
            fh = 3.0
            asm.append("высота этажа не задана — принята 3.0 м (UN-01 п. 5.2: не менее 2.8 м)")
        btype = r.building_type or BuildingType.residential
        system = r.structural_system or StructuralSystem.monolithic_frame
        site = r.site
        city_row = T.CITIES.get(site.city or "")
        snow, wind, frost = site.snow_district, site.wind_district, site.frost_depth_m
        if city_row:
            if snow is None:
                snow = city_row[0]
                asm.append(f"снеговой район {snow} — по городу {site.city} (UN-02 табл. 10.2)")
            if wind is None:
                wind = city_row[1]
                asm.append(f"ветровой район {wind} — по городу {site.city} (UN-02 табл. 10.2)")
            if frost is None:
                frost = city_row[2]
                asm.append(f"глубина промерзания {frost} м — по городу {site.city} (UN-02 табл. 10.2)")
        if snow is None or wind is None:
            raise AgentInputError("не заданы снеговой/ветровой районы и город не найден в UN-02 табл. 10.2")
        soil = site.soil
        if soil is None:
            soil = "loam"
            asm.append("грунт не задан — принят суглинок; уточнить по инженерно-геологическим изысканиям")
        if frost is None:
            if soil in T.HEAVING_SOILS:
                raise AgentInputError("для пучинистого грунта нужна нормативная глубина промерзания")
            frost = 0.0
        return cls(r.length_m, r.width_m, r.floors, fh, btype, system, soil, snow, wind, frost,  # type: ignore[arg-type]
                   site.city, asm)


# ------------------------------------------------------------------ путь нагрузки по моделям


def floor_levels(arch: ArchitecturalDesign) -> list[str]:
    """Имена этажей (без уровня кровли)."""
    return [lv.name for lv in arch.levels if lv.height_m > 0]


def corridor_band(arch: ArchitecturalDesign) -> tuple[float, float] | None:
    ys = arch.grid.y_m
    return (ys[1], ys[2]) if len(ys) == 4 else None


def building_loads(p: BuildingParams, slab_t: float) -> LoadSet:
    return collect_loads(slab_thickness_m=slab_t, building_type=p.building_type,
                         snow_district=p.snow_district, wind_district=p.wind_district)


def ext_wall_thickness(arch: ArchitecturalDesign) -> float:
    return next(w.thickness_m for w in arch.walls if w.kind == "exterior")


def ground_column_loads(p: BuildingParams, arch: ArchitecturalDesign, columns: list[Column], slab_t: float,
                        loads: LoadSet) -> dict[str, ColumnLoad]:
    """N для колонн первого этажа (у обреза фундамента)."""
    levels = floor_levels(arch)
    l1 = levels[0]
    _, ext_q = masonry_wall_kn_per_m(ext_wall_thickness(arch), p.floor_height_m - slab_t)
    out = {}
    xs, ys = arch.grid.x_m, arch.grid.y_m
    for c in columns:
        if c.level != l1:
            continue
        ix = min(range(len(xs)), key=lambda i: abs(xs[i] - c.at.x))
        iy = min(range(len(ys)), key=lambda j: abs(ys[j] - c.at.y))
        out[c.id] = column_load(c.id, ix, iy, arch.grid, loads, floors_supported=len(levels) - 1,
                                n_levels=len(levels), floor_height_m=p.floor_height_m, slab_thickness_m=slab_t,
                                section_m=c.section_m[0], corridor_y=corridor_band(arch), ext_wall_kn_per_m=ext_q)
    return out


def wall_tributary_width(arch: ArchitecturalDesign, wall_id: str) -> float:
    """Плиты опираются на продольные стены (вдоль X): грузовая ширина — половины соседних пролётов по Y."""
    w = next(x for x in arch.walls if x.id == wall_id)
    if abs(w.start.y - w.end.y) > 1e-6:          # поперечная стена: плиты на неё не опираются
        return 0.0
    ys = arch.grid.y_m
    j = min(range(len(ys)), key=lambda k: abs(ys[k] - w.start.y))
    lo = ys[j] if j == 0 else (ys[j - 1] + ys[j]) / 2
    hi = ys[j] if j == len(ys) - 1 else (ys[j] + ys[j + 1]) / 2
    return hi - lo


def ground_wall_loads(p: BuildingParams, arch: ArchitecturalDesign, slab_t: float, loads: LoadSet) -> dict:
    levels = floor_levels(arch)
    out = {}
    for w in arch.walls:
        if w.level != levels[0] or not (w.load_bearing or w.kind == "exterior"):
            continue   # ленты — под несущими и наружными стенами (наружные несут хотя бы свой вес)
        out[w.id] = wall_strip_load(w.id, wall_tributary_width(arch, w.id), loads,
                                    floors_supported=len(levels) - 1, n_levels=len(levels),
                                    wall_thickness_m=w.thickness_m, wall_height_m=p.floor_height_m - slab_t)
    return out
