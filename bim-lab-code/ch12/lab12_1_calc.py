# ch12/lab12_1_calc.py
"""Лаба 12.1. Расчётная библиотека: сбор нагрузок, колонна, столбчатый фундамент, плита, смета.
Каждое число сверяем с ручным расчётом (assert): код обязан давать то же, что инженер на бумаге.

  python ch12/lab12_1_calc.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.calc import norms_tables as T  # noqa: E402
from bimai.calc.estimate import estimate_from_quantities  # noqa: E402
from bimai.calc.foundation import min_depth, size_footing  # noqa: E402
from bimai.calc.loads import collect_loads, column_load, wall_strip_load  # noqa: E402
from bimai.calc.members import column_stress, slab_bending, slab_thickness  # noqa: E402
from bimai.schemas import BuildingType, Grid  # noqa: E402


def close(a: float, b: float, tol: float = 0.01) -> bool:
    return abs(a - b) <= tol


# ---------------------------------------------------------------- 1. нагрузки на 1 м² (Казань)
snow_d, wind_d, frost = T.CITIES["Казань"]
t = slab_thickness(6.0)
loads = collect_loads(slab_thickness_m=t, building_type=BuildingType.residential,
                      snow_district=snow_d, wind_district=wind_d)
print(f"1. Нагрузки (Казань: снег {snow_d}, ветер {wind_d}; плита h = {t} м)")
print(f"{'нагрузка':<42}{'норм.':>7}{'γf':>6}{'расч.':>8}  пункт")
for it in loads.items():
    print(f"{it.name:<42}{it.normative_kpa:>7.2f}{it.gamma_f:>6.2f}{it.design_kpa:>8.3f}  "
          f"{it.citation.doc_id} п. {it.citation.clause_id}")
hand_floor = 0.20 * 25 * 1.1 + 1.2 * 1.3 + 0.5 * 1.2
hand_roof = 0.20 * 25 * 1.1 + 1.0 * 1.3 + 2.0 * 1.4
print(f"перекрытие, постоянная: {loads.floor_dead_design} кПа (вручную {hand_floor:.2f})")
print(f"покрытие + снег:        {loads.roof_design} кПа (вручную {hand_roof:.2f})")
assert close(loads.floor_dead_design, hand_floor) and close(loads.roof_design, hand_roof)

# ---------------------------------------------------------------- 2. колонна 2/Б
grid = Grid(x_m=[0, 6, 12, 18, 24, 30, 36], y_m=[0, 6, 8, 14])
cl = column_load("2Б", 1, 1, grid, loads, floors_supported=8, n_levels=9, floor_height_m=3.0,
                 slab_thickness_m=t, section_m=0.4, corridor_y=(6, 8))
print("\n2. Нагрузка на колонну")
print(cl.explain())
hand_n = 7.66 * 24 * 8 + (1.95 * 18 + 3.6 * 6) * 8 + 9.6 * 24 + 0.4 ** 2 * 3 * 25 * 1.1 * 9
print(f"вручную: N = {hand_n:.2f} кН")
assert close(cl.total_kn, hand_n)
cs = column_stress(cl.total_kn, 0.4, "B25")
print(f"σ = N/A = {cl.total_kn:.1f} / 0.16 = {cs.sigma_mpa} МПа; Rb(B25) = {cs.rb_mpa} МПа; σ/Rb = {cs.utilization}")

# ---------------------------------------------------------------- 3. столбчатый фундамент под ней
d = min_depth("loam", frost)
pad = size_footing("pad", cl.total_kn, "loam", d)
print(f"\n3. Столбчатый фундамент: d = max(промерзание {frost}; 0.5) = {d} м, подбор b с шагом 0.1 м")
for b, p, r in pad.iterations[-3:]:
    print(f"   b = {b:.1f} м: p = {p:7.2f} кПа, R = {r:7.2f} кПа → {'OK' if p <= r else 'мало'}")
print(pad.explain())
b = pad.b_m
hand_r = 220 * (1 + 0.05 * (b - 1)) * (d + 2) / 4
hand_p = (cl.total_kn + 20 * b * b * d) / (b * b)
print(f"вручную: R = {hand_r:.2f} кПа, p = {hand_p:.2f} кПа")
assert close(pad.r_kpa, hand_r) and close(pad.p_kpa, hand_p) and pad.ok

# ---------------------------------------------------------------- 4. ленточный фундамент (кирпичный дом)
sl = collect_loads(slab_thickness_m=0.16, building_type=BuildingType.residential, snow_district="III",
                   wind_district="I")
wl = wall_strip_load("W-A", 3.0, sl, floors_supported=4, n_levels=5, wall_thickness_m=0.38, wall_height_m=2.84)
strip = size_footing("strip", wl.total_kn_per_m, "sandy_loam", min_depth("sandy_loam", 1.4), b_min=0.6)
print(f"\n4. Лента под наружной стеной 5-этажного кирпичного дома (Москва, супесь): "
      f"q = {wl.slabs_kn_per_m} + {wl.roof_kn_per_m} + {wl.self_kn_per_m} = {wl.total_kn_per_m} кН/м")
print(strip.explain())

# ---------------------------------------------------------------- 5. плита перекрытия: изгиб
q = loads.floor_dead_design + loads.live_main.design_kpa
sb = slab_bending(q, 6.0, t)
print(f"\n5. Плита: q = {q:.2f} кПа, M = qL²/8 = {q:.2f}·36/8 = {sb.m_knm_per_m} кН·м/м; h0 = {sb.h0_m} м; "
      f"αm = {sb.alpha_m}; As ≈ {sb.as_cm2_per_m} см²/м")
assert close(sb.m_knm_per_m, q * 36 / 8)

# ---------------------------------------------------------------- 6. смета: НР, СП, НДС
est = estimate_from_quantities({"УР-02-004": 10.0, "УР-01-001": 100.0})
print("\n6. Мини-смета")
for ln in est.lines:
    print(f"   {ln.code} {ln.name}: {ln.qty} {ln.unit} × {ln.unit_price_rub:,.0f} = {ln.total_rub:,.0f} ₽")
print(f"   ПЗ = {est.direct_costs_rub:,.0f}; НР 12 % = {est.overhead_rub:,.0f}; СП 8 % = {est.profit_rub:,.0f}; "
      f"НДС 22 % = {est.vat_rub:,.0f}; итого = {est.total_rub:,.0f} ₽")
pz = 10 * 22_500 + 100 * 650
nr = round(pz * 0.12)
sp = round((pz + nr) * 0.08)
nds = round((pz + nr + sp) * 0.22)          # 77 172.48 → 77 172 (UN-08 п. 4.6: до целых рублей)
print(f"   вручную: {pz} + {nr} + {sp} + {nds} = {pz + nr + sp + nds} ₽")
assert est.total_rub == pz + nr + sp + nds
print("\nВсе ручные проверки совпали с кодом.")
