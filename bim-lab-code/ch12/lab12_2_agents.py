# ch12/lab12_2_agents.py
"""Лаба 12.2. Четыре агента на эталонной спецификации: 9-этажный жилой дом в Казани, 36×14 м,
монолитный каркас, суглинок. Без LLM — полностью детерминированный путь.
Результаты сохраняются в runs/ch12/*.json (их использует гл. 13).

  python ch12/lab12_2_agents.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.agents import ArchitectAgent, EstimatorAgent, LoadsAgent, StructuralAgent  # noqa: E402
from bimai.agents.sample import sample_spec  # noqa: E402

OUT = Path("runs/ch12")
OUT.mkdir(parents=True, exist_ok=True)


def rub(x: float) -> str:
    return f"{x:,.0f}".replace(",", " ") + " ₽"


spec = sample_spec()
print("Запрос:", spec.request.raw_text)

# ---------------------------------------------------------------- архитектор
arch = ArchitectAgent().run(spec)
print("\n=== Архитектор ===")
print(f"оси X: {arch.grid.x_m}\nоси Y: {arch.grid.y_m}")
print(f"уровней {len(arch.levels)} (последний — {arch.levels[-1].name} на {arch.levels[-1].elevation_m} м), "
      f"стен {len(arch.walls)}, проёмов {len(arch.openings)}, помещений {len(arch.rooms)}")
for r in [r for r in arch.rooms if r.level == "L1"][:4]:
    print(f"  {r.id:<12} {r.name:<24} {r.area_m2:6.2f} м²")
for n in arch.notes:
    print("  •", n)

# ---------------------------------------------------------------- конструктор
sa = StructuralAgent()
struct = sa.run(spec, arch)
print("\n=== Конструктор ===")
print(f"колонн {len(struct.columns)}, плит {len(struct.slabs)}, фундаментов {len(struct.foundations)}: "
      f"{[(f.id, f.kind, f.width_m, f.depth_m) for f in struct.foundations]}")
print("материалы:", struct.materials)
for n in struct.notes:
    print("  •", n)
pads = next(v for v in sa.details["variants"] if v.kind == "pad")
widths = sorted({c.b_m for c in pads.checks.values()})
print(f"  ширины столбчатых по колоннам: {widths} м")

# ---------------------------------------------------------------- расчётчик
la = LoadsAgent()
rep = la.run(spec, arch, struct)
print("\n=== Расчётчик: нагрузки, кПа ===")
print(f"{'нагрузка':<42}{'вид':<6}{'норм.':>7}{'γf':>6}{'расч.':>8}  источник")
for it in rep.items:
    print(f"{it.name:<42}{it.kind:<6}{it.normative_kpa:>7.2f}{it.gamma_f:>6.2f}{it.design_kpa:>8.3f}  "
          f"{it.citation.doc_id} п. {it.citation.clause_id}")
print("\nПроверка фундаментов:")
for ch in rep.foundation_checks:
    print(f"  {ch.foundation_id}: N = {ch.design_load_kn:.0f} кН, A = {ch.base_area_m2:g} м², "
          f"p = {ch.pressure_kpa} кПа, R = {ch.soil_resistance_kpa} кПа, p/R = {ch.utilization} → "
          f"{'OK' if ch.ok else 'НЕТ'}")
print(la.details["checks"]["F-SLAB"].explain())
for n in rep.notes:
    print("  •", n)

# ---------------------------------------------------------------- сметчик
ea = EstimatorAgent()
est = ea.run(spec, arch, struct)
print("\n=== Сметчик ===")
print(f"{'код':<10}{'работа':<34}{'ед.':>4}{'кол-во':>10}{'цена':>9}{'сумма, ₽':>14}")
for ln in est.lines:
    print(f"{ln.code:<10}{ln.name:<34}{ln.unit:>4}{ln.qty:>10.2f}{ln.unit_price_rub:>9.0f}{ln.total_rub:>14,.0f}")
print(f"ПЗ {rub(est.direct_costs_rub)} | НР {rub(est.overhead_rub)} | СП {rub(est.profit_rub)} | "
      f"НДС {rub(est.vat_rub)}\nИТОГО {rub(est.total_rub)} ({est.price_level}); "
      f"на 1 м² площади этажей (36×14×9) {rub(est.total_rub / (36 * 14 * 9))}")

for name, obj in (("architecture", arch), ("structure", struct), ("loads", rep), ("estimate", est)):
    (OUT / f"{name}.json").write_text(obj.model_dump_json(indent=1), encoding="utf-8")
(OUT / "spec.json").write_text(spec.model_dump_json(indent=1), encoding="utf-8")
print("\nсохранено:", sorted(p.name for p in OUT.glob("*.json")))
