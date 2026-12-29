"""Проверка учебного корпуса норм UN-01…UN-09 и эталона retrieval_qa.jsonl."""
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai import GOLDEN_DIR  # noqa: E402
from bimai.corpus import load_clauses  # noqa: E402


@pytest.fixture(scope="module")
def clauses():
    return load_clauses()


@pytest.fixture(scope="module")
def by_id(clauses):
    return {(c.doc_id, c.clause_id): c for c in clauses}


def text(by_id, doc_id, clause_id):
    assert (doc_id, clause_id) in by_id, f"нет пункта {doc_id} {clause_id}"
    return by_id[(doc_id, clause_id)].text


def test_nine_documents(clauses):
    docs = {c.doc_id for c in clauses}
    assert docs == {f"UN-0{i}" for i in range(1, 10)}


def test_clause_counts(clauses):
    counts = Counter(c.doc_id for c in clauses)
    for doc_id, n in counts.items():
        assert 20 <= n <= 35, f"{doc_id}: {n} пунктов"


def test_unique_and_nonempty(clauses):
    keys = [(c.doc_id, c.clause_id) for c in clauses]
    assert len(keys) == len(set(keys))
    for c in clauses:
        assert c.text.strip(), f"пустой пункт {c.doc_id} {c.clause_id}"
        assert c.section, f"нет раздела у {c.doc_id} {c.clause_id}"
        assert c.edition == "учебная-2026"
        assert c.based_on


def test_disclaimer_first_clause(by_id):
    for i in range(1, 10):
        t = text(by_id, f"UN-0{i}", "1.1")
        assert "учебн" in t and "по мотивам" in t and "действующую редакцию" in t


def test_golden_retrieval_qa(by_id):
    rows = [json.loads(line) for line in (GOLDEN_DIR / "retrieval_qa.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 80
    assert len({r["id"] for r in rows}) == 80
    for r in rows:
        assert r["question"].strip() and r["answer"].strip() and r["gold"]
        for g in r["gold"]:
            assert (g["doc_id"], g["clause_id"]) in by_id, f"{r['id']}: нет {g}"


@pytest.mark.parametrize("doc_id,clause_id,needles", [
    ("UN-02", "6.2", ["0.5", "1.0", "1.5", "2.0", "2.5", "3.0", "3.5", "4.0"]),
    ("UN-02", "6.1", ["S0 = ce · ct · μ · Sg"]),
    ("UN-02", "6.3", ["12°", "μ = 1"]),
    ("UN-02", "6.4", ["1.4"]),
    ("UN-02", "7.2", ["0.17", "0.23", "0.30", "0.38", "0.48", "0.60", "0.73", "0.85"]),
    ("UN-02", "7.3", ["1.4"]),
    ("UN-02", "5.2", ["1.5", "2.0", "3.0", "0.7", "5.0"]),
    ("UN-02", "5.3", ["1.3", "1.2", "2.0 кПа"]),
    ("UN-02", "4.1", ["1.05", "1.1", "1.2", "1.3"]),
    ("UN-02", "4.2", ["25", "18"]),
    ("UN-02", "4.3", ["1.2", "1.0", "0.5"]),
    ("UN-02", "10.2", ["| Казань | IV | II | 1.6 |", "| Новосибирск | IV | III | 2.2 |",
                       "| Сочи | II | IV | 0.4 |", "| Мурманск | V | IV | 2.0 |"]),
    ("UN-03", "5.1", ["| Песок | 300 |", "| Супесь | 250 |", "| Суглинок | 220 |", "| Глина | 200 |"]),
    ("UN-03", "5.2", ["R = R0 · (1 + 0.05 · (b − 1)) · (d + 2) / 4", "0.5 ≤ d ≤ 2.5"]),
    ("UN-03", "4.1", ["нормативной глубины промерзания"]),
    ("UN-03", "4.2", ["0.5 м"]),
    ("UN-03", "6.1", ["p = (N + G_ф) / A", "20 кН/м³"]),
    ("UN-03", "7.1", ["| 10 |", "| 12 |"]),
    ("UN-04", "3.2", ["8.5", "11.5", "14.5", "17.0", "19.5", "22.0", "0.75", "1.40"]),
    ("UN-04", "3.3", ["| A240 | 210 |", "| A400 | 350 |", "| A500 | 435 |"]),
    ("UN-04", "5.1", ["0.16 м", "L/30"]),
    ("UN-04", "5.2", ["| 20 |", "| 30 |", "| 40 |"]),
    ("UN-04", "5.3", ["0.3×0.3", "0.4×0.4"]),
    ("UN-01", "5.1", ["2.5 м", "2.7 м"]),
    ("UN-01", "5.2", ["2.8 м"]),
    ("UN-01", "6.1", ["12 м", "28 м", "2100×1100 мм"]),
    ("UN-01", "4.1", ["| 28 |", "| 44 |", "| 56 |", "| 70 |"]),
    ("UN-01", "6.3", ["1.4 м", "1.6 м", "40 м"]),
    ("UN-01", "6.4", ["1.05 м"]),
    ("UN-05", "4.1", ["1.5", "1.9", "2.2", "2.5"]),
    ("UN-05", "6.1", ["0.38 м", "UN-09"]),
    ("UN-06", "4.1", ["500 м²"]),
    ("UN-06", "4.2", ["0.8 м", "1.2 м", "50 человек"]),
    ("UN-06", "4.3", ["1.9 м"]),
    ("UN-06", "5.1", ["28 м", "незадымляемые"]),
    ("UN-07", "2.1", ["ПЗ", "ПЗУ", "АР", "КР", "ИОС", "ПОС", "ПБ", "ОДИ", "ЭЭ", "СМ"]),
    ("UN-08", "5.2", ["| УР-03-002 |", "24 000", "| УР-01-001 |", "| 650 |", "| УР-07-001 |", "4 100"]),
    ("UN-08", "4.2", ["12 %"]),
    ("UN-08", "4.3", ["8 %", "(ПЗ + НР)"]),
    ("UN-08", "4.4", ["22 %", "(ПЗ + НР + СП)"]),
    ("UN-09", "3.3", ["| Москва | 3.13 |", "| Казань | 3.35 |", "| Новосибирск | 3.87 |", "| Сочи | 1.94 |"]),
])
def test_pinned_values(by_id, doc_id, clause_id, needles):
    t = text(by_id, doc_id, clause_id)
    for n in needles:
        assert n in t, f"{doc_id} п. {clause_id}: нет «{n}»"


def test_rate_line_ur_03_002(by_id):
    t = text(by_id, "UN-08", "5.2")
    line = next(ln for ln in t.splitlines() if "УР-03-002" in ln)
    assert "24 000" in line or "24000" in line
    assert "м³" in line


def test_all_15_rates_present(by_id):
    t = text(by_id, "UN-08", "5.2")
    codes = ["УР-01-001", "УР-01-002", "УР-02-001", "УР-02-002", "УР-02-003", "УР-02-004",
             "УР-03-001", "УР-03-002", "УР-03-003", "УР-04-001", "УР-04-002", "УР-05-001",
             "УР-06-001", "УР-06-002", "УР-07-001"]
    for code in codes:
        assert f"| {code} |" in t
