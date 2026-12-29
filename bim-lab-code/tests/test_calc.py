"""Тесты расчётной библиотеки гл. 12 (bimai.calc) и сверка таблиц с корпусом норм."""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai import NORMS_DIR  # noqa: E402
from bimai.calc import norms_tables as T  # noqa: E402
from bimai.calc.citations import REFS, verify_refs  # noqa: E402
from bimai.calc.estimate import estimate_from_quantities  # noqa: E402
from bimai.calc.foundation import check_footing, footprints_overlap, min_depth, size_footing, soil_resistance  # noqa: E402
from bimai.calc.loads import collect_loads, column_load, live_gamma, snow_item, tributary, wind_item  # noqa: E402
from bimai.calc.members import column_section, column_stress, slab_bending, slab_thickness  # noqa: E402
from bimai.schemas import BuildingType, Grid  # noqa: E402


def test_snow_and_wind_pinned_values():
    assert [T.SNOW_SG_KPA[k] for k in ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"]] == \
        [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    s = snow_item("IV")
    assert (s.normative_kpa, s.gamma_f, s.design_kpa) == (2.0, 1.4, 2.8)
    w = wind_item("II")
    assert (w.normative_kpa, w.design_kpa) == (0.30, 0.42)


@pytest.mark.parametrize("qn,g", [(1.5, 1.3), (0.7, 1.3), (2.0, 1.2), (3.0, 1.2), (5.0, 1.2)])
def test_live_gamma_threshold(qn, g):
    assert live_gamma(qn) == g


def test_collect_loads_kazan():
    ls = collect_loads(slab_thickness_m=0.2, building_type=BuildingType.residential, snow_district="IV",
                       wind_district="II")
    assert ls.floor_dead_design == pytest.approx(5.5 + 1.56 + 0.6)
    assert ls.roof_design == pytest.approx(5.5 + 1.3 + 2.8)
    assert ls.live_corridor is not None and ls.live_corridor.design_kpa == pytest.approx(3.6)
    assert all(i.citation is not None for i in ls.items())


def test_tributary():
    xs = [0, 6, 12]
    assert tributary(xs, 0) == (0, 3) and tributary(xs, 1) == (3, 9) and tributary(xs, 2) == (9, 12)


def test_column_load_hand_check():
    ls = collect_loads(slab_thickness_m=0.2, building_type=BuildingType.residential, snow_district="IV",
                       wind_district="II")
    g = Grid(x_m=[0, 6, 12, 18, 24, 30, 36], y_m=[0, 6, 8, 14])
    cl = column_load("2Б", 1, 1, g, ls, floors_supported=8, n_levels=9, floor_height_m=3.0, slab_thickness_m=0.2,
                     section_m=0.4, corridor_y=(6, 8))
    assert cl.area_m2 == 24 and cl.corridor_area_m2 == 6
    assert cl.total_kn == pytest.approx(2273.52, abs=0.01)


def test_soil_resistance_formula_and_range():
    assert soil_resistance("loam", 1.0, 2.0) == 220.0
    assert soil_resistance("loam", 3.5, 1.6) == pytest.approx(220 * 1.125 * 0.9)
    with pytest.raises(ValueError):
        soil_resistance("sand", 1.0, 3.0)


def test_min_depth():
    assert min_depth("loam", 1.6) == 1.6
    assert min_depth("sand", 2.2) == 0.5
    assert min_depth("clay", 0.4) == 0.5
    with pytest.raises(ValueError):
        min_depth("clay", None)


def test_size_pad_hand_check():
    pad = size_footing("pad", 2273.52, "loam", 1.6)
    assert pad.b_m == 3.5 and pad.ok
    assert pad.p_kpa == pytest.approx((2273.52 + 20 * 12.25 * 1.6) / 12.25, abs=0.01)
    assert pad.iterations[-2][1] > pad.iterations[-2][2]          # на 3.4 м не проходило


def test_strip_and_slab_checks():
    s = check_footing("strip", 200.0, 1.2, 1.0, "sand")
    assert s.area_m2 == 1.2 and s.g_kn == pytest.approx(24.0)
    with pytest.raises(ValueError):
        check_footing("slab", 1000, 10, 1.0, "sand")
    sl = check_footing("slab", 50_000, 14, 1.6, "loam", area_m2=504)
    assert sl.ok


def test_size_footing_fails_gracefully():
    r = size_footing("pad", 50_000, "clay", 1.5, b_max=3.0)
    assert not r.ok and r.b_m == 3.0


def test_overlap():
    assert footprints_overlap([("a", 0, 6), ("b", 0, 8)], {"a": 3.5, "b": 3.5}) == [("a", "b")]
    assert footprints_overlap([("a", 0, 0), ("b", 6, 0)], {"a": 3.5, "b": 3.5}) == []


def test_members():
    assert slab_thickness(4.0) == 0.16
    assert slab_thickness(6.0) == 0.20
    assert slab_thickness(7.2) == 0.24
    assert column_section(9) == 0.4 and column_section(5) == 0.3
    cs = column_stress(1600, 0.4, "B25")
    assert cs.sigma_mpa == 10.0 and cs.utilization == pytest.approx(10 / 14.5, abs=1e-3)
    sb = slab_bending(10.0, 6.0, 0.2)
    assert sb.m_knm_per_m == 45.0 and sb.ok


def test_estimate_markups():
    est = estimate_from_quantities({"УР-02-004": 10.0, "УР-01-001": 100.0})
    assert est.direct_costs_rub == 290_000
    assert (est.overhead_rub, est.profit_rub, est.vat_rub) == (34_800, 25_984, 77_172)   # 77 172.48 → 77 172
    assert est.total_rub == 427_956
    assert est.price_level == "учебный, 2026-Q4"


def test_estimate_matches_un08_example():
    """UN-08 п. 7.1: ПЗ = 1 000 000 → итого 1 475 712 руб."""
    est = estimate_from_quantities({"УР-03-001": 25.0, "УР-05-001": 62.5})   # 800 000 + 200 000
    assert est.direct_costs_rub == 1_000_000
    assert (est.overhead_rub, est.profit_rub, est.vat_rub, est.total_rub) == (120_000, 89_600, 266_112, 1_475_712)


# ---------------------------------------------------------------- сверка с корпусом (если он уже есть)

def _corpus():
    from bimai.corpus import load_clauses
    return load_clauses() if list(Path(NORMS_DIR).glob("UN-*.md")) else []


def test_refs_point_to_existing_clauses():
    clauses = _corpus()
    docs = {c.doc_id for c in clauses}
    needed = {doc for doc, _, _ in REFS.values()}
    if not needed <= docs:
        pytest.skip(f"в корпусе пока нет {sorted(needed - docs)}")
    bad = [r for r in verify_refs(clauses) if not r[1]]
    assert not bad, bad


def _clause_text(clauses, doc, cid):
    return next(c.text for c in clauses if c.doc_id == doc and c.clause_id == cid)


def test_tables_match_corpus():
    clauses = _corpus()
    docs = {c.doc_id for c in clauses}
    if not {"UN-02", "UN-03", "UN-04"} <= docs:
        pytest.skip("корпус UN-02/03/04 ещё не готов")
    t62 = _clause_text(clauses, "UN-02", "6.2")
    assert "| 0.5 | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 | 3.5 | 4.0 |" in t62
    t72 = _clause_text(clauses, "UN-02", "7.2")
    assert "| 0.17 | 0.23 | 0.30 | 0.38 | 0.48 | 0.60 | 0.73 | 0.85 |" in t72
    t102 = _clause_text(clauses, "UN-02", "10.2")
    for city, (snow, wind, frost) in T.CITIES.items():
        assert re.search(rf"\| {city} \| {snow} \| {wind} \| {frost} \|", t102), city
    t51 = _clause_text(clauses, "UN-03", "5.1")
    for name, r0 in (("Песок", 300), ("Супесь", 250), ("Суглинок", 220), ("Глина", 200)):
        assert f"| {name} | {r0} |" in t51
    if "UN-08" in docs:
        text = "\n".join(c.text for c in clauses if c.doc_id == "UN-08")
        for code, (_, _, price) in T.PRICES.items():
            assert code in text, code
            price_s = f"{price:,.0f}".replace(",", " ")
            assert price_s in text or f"{price:.0f}" in text, (code, price_s)
