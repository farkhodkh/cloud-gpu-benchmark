"""Ссылки на пункты учебных норм для результатов расчёта (гл. 12).

Каждое число в LoadReport несёт Citation: из какого документа и пункта оно взято. Номера пунктов
зафиксированы здесь и проверяются по корпусу функцией verify_refs (тест tests/test_calc.py):
в тексте пункта должна встречаться ключевая фраза. Если корпус поменяли — тест покажет, какая ссылка
устарела.
"""
from __future__ import annotations

from bimai.schemas import Citation, NormClause

# ключ → (doc_id, clause_id, фраза, которая обязана быть в тексте пункта)
REFS: dict[str, tuple[str, str, str]] = {
    "dead_gamma": ("UN-02", "4.1", "Коэффициенты надёжности по нагрузке γf для веса конструкций"),
    "unit_weight": ("UN-02", "4.2", "Удельный вес"),
    "finishes": ("UN-02", "4.3", "Полы и стяжка"),
    "slab_self": ("UN-02", "4.4", "g = h · 25"),
    "live": ("UN-02", "5.2", "Квартиры жилых зданий"),
    "live_gamma": ("UN-02", "5.3", "1.3 при нормативном значении менее 2.0"),
    "snow_sg": ("UN-02", "6.2", "Вес снегового покрова Sg"),
    "snow_mu": ("UN-02", "6.3", "μ = 1"),
    "snow_gamma": ("UN-02", "6.4", "1.4"),
    "wind_w0": ("UN-02", "7.2", "w0"),
    "wind_gamma": ("UN-02", "7.3", "1.4"),
    "column_load": ("UN-02", "9.2", "грузовой площади"),
    "cities": ("UN-02", "10.2", "Казань"),
    "frost_depth": ("UN-03", "4.1", "не менее нормативной глубины промерзания"),
    "sand_depth": ("UN-03", "4.2", "не менее 0.5 м"),
    "soil_r0": ("UN-03", "5.1", "Суглинок"),
    "soil_r_formula": ("UN-03", "5.2", "R = R0 · (1 + 0.05 · (b − 1)) · (d + 2) / 4"),
    "pressure": ("UN-03", "6.1", "G_ф = 20 кН/м³ · A · d"),
    "p_le_r": ("UN-03", "6.2", "p ≤ R"),
    "strip_per_m": ("UN-03", "6.4", "1 погонный метр"),
    "slab_foundation": ("UN-03", "8.3", "Фундаментные плиты"),
    "concrete_prep": ("UN-03", "8.4", "100 мм"),
    "concrete_rb": ("UN-04", "3.2", "Rb"),
    "rebar_rs": ("UN-04", "3.3", "Rs"),
    "slab_thickness": ("UN-04", "5.1", "не менее 0.16 м и не менее L/30"),
    "column_section": ("UN-04", "5.3", "0.3×0.3"),
    "floor_height": ("UN-01", "5.2", "не менее 2.8 м"),
    "lifts": ("UN-01", "6.1", "12 м"),
    "corridor_width": ("UN-01", "6.3", "1.4 м"),
    "min_apartment": ("UN-01", "4.1", "Минимальная площадь квартир"),
    "evac_exits": ("UN-06", "4.1", "500 м²"),
    "smokeproof": ("UN-06", "5.1", "28 м"),
    "brick_wall": ("UN-05", "6.1", "не менее 0.38 м"),
    "est_direct": ("UN-08", "4.1", "ПЗ = Σ (Vi · Ci)"),
    "est_overhead": ("UN-08", "4.2", "НР = 0.12 · ПЗ"),
    "est_profit": ("UN-08", "4.3", "СП = 0.08 · (ПЗ + НР)"),
    "est_vat": ("UN-08", "4.4", "22 %"),
    "est_rounding": ("UN-08", "4.6", "до целых рублей"),
    "est_prices": ("UN-08", "5.2", "УР-02-003"),
}


def cite(key: str, quote: str = "") -> Citation:
    """Citation по ключу из REFS. quote — короткая цитата (по умолчанию — ключевая фраза)."""
    doc_id, clause_id, phrase = REFS[key]
    return Citation(doc_id=doc_id, clause_id=clause_id, quote=quote or phrase)


def verify_refs(clauses: list[NormClause]) -> list[tuple[str, bool, str]]:
    """Сверка REFS с корпусом: (ключ, найдено ли, пояснение). Если пункт не найден или в нём нет
    фразы — подсказывает, в каком пункте того же документа фраза встречается."""
    by_id = {(c.doc_id, c.clause_id): c for c in clauses}
    out: list[tuple[str, bool, str]] = []
    for key, (doc, cid, phrase) in REFS.items():
        c = by_id.get((doc, cid))
        if c is not None and phrase in c.text:
            out.append((key, True, f"{doc} п. {cid}"))
            continue
        where = [x.clause_id for x in clauses if x.doc_id == doc and phrase in x.text]
        out.append((key, False, f"{doc} п. {cid}: фраза не найдена; встречается в п. {where or '—'}"))
    return out
