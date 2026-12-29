"""Тесты bimai.ingest: колонтитулы, переносы, таблицы, пункты, экспорт, качество, редакции."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai import NORMS_DIR  # noqa: E402
from bimai.corpus import load_clauses, parse_norm_markdown  # noqa: E402
from bimai.ingest import (NormDocument, dedup_clauses, diff_editions, extract_meta, html_to_lines,  # noqa: E402
                          join_wrapped, lines_to_clauses, normalize_text, quality_report,
                          remove_headers_footers, to_markdown)

META = {"doc_id": "T-01", "title": "Тест", "edition": "1"}
LINES = [
    "1 Общие положения",
    "    1.1 Первый пункт с перено-",
    "сом слова и второй строкой.",
    "    1.2 Нагрузки принимают по таблице 1.2.",
    "Таблица 1.2 — Нагрузки",
    "",
    "Помещение            q, кПа",
    "Квартиры             1.5",
    "Продолжение таблицы 1.2",
    "Помещение            q, кПа",
    "Склады               5.0",
    "2 Второй раздел",
    "    2.1 Ширина не менее",
    "1.4 м при длине до 40 м.",          # «1.4 м» в начале строки — не новый пункт
]


def test_join_wrapped_dehyphenates():
    assert join_wrapped(["расчё-", "та и про-", "верки"]) == "расчёта и проверки"
    assert join_wrapped(["УР-", "03-002"]) == "УР- 03-002"                 # после дефиса цифра — не перенос


def test_lines_to_clauses_structure_and_table():
    cl = lines_to_clauses(LINES, META)
    assert [c.clause_id for c in cl] == ["1.1", "1.2", "2.1"]
    assert cl[0].text == "Первый пункт с переносом слова и второй строкой."
    assert cl[0].section == "1 Общие положения" and cl[2].section == "2 Второй раздел"
    assert "| Квартиры | 1.5 |" in cl[1].text and "| Склады | 5.0 |" in cl[1].text
    assert cl[1].text.count("Помещение") == 1                           # повтор шапки убран
    assert cl[2].text == "Ширина не менее 1.4 м при длине до 40 м."


def test_remove_headers_footers():
    body = ["Первая строка", "вторая про нагрузки", "третья про бетон", "четвёртая про грунт", "пятая про снег"]
    pages = ["UN-02 Нагрузки     Редакция 1\n" + "\n".join(body[i:] + body[:i]) + f"\nУчебный документ   {i + 1}"
             for i in range(5)]
    lines, removed = remove_headers_footers(pages)
    assert all(len(pl) == 5 for pl in lines) and len(removed) == 10
    assert not any("Учебный" in ln or "Редакция" in ln for pl in lines for ln in pl)


def test_extract_meta():
    m = extract_meta(["UN-02", "Нагрузки и воздействия", "Редакция: учебная-2027", "Дата введения: 2027-03-01",
                      "Статус: заменен"])
    assert m == {"doc_id": "UN-02", "title": "Нагрузки и воздействия", "edition": "учебная-2027",
                 "date": "2027-03-01", "status": "заменён"}


def test_html_to_lines_and_parse():
    html = ("<h2>3 Бетон</h2><p>3.1 Класс бетона не ниже B20.</p><p>Таблица 3.1 — Rb</p>"
            "<table><tr><td>Класс</td><td>Rb, МПа</td></tr><tr><td>B25</td><td>14.5</td></tr></table>")
    cl = lines_to_clauses(html_to_lines(html), META)
    assert len(cl) == 1 and "| B25 | 14.5 |" in cl[0].text


def test_markdown_roundtrip_real_doc():
    src = parse_norm_markdown((NORMS_DIR / "UN-02.md").read_text(encoding="utf-8"))
    meta = {"doc_id": "UN-02", "title": src[0].doc_title, "edition": src[0].edition, "based_on": src[0].based_on}
    back = parse_norm_markdown(to_markdown(NormDocument(meta, src)))
    assert [(c.clause_id, normalize_text(c.text)) for c in back] == [(c.clause_id, normalize_text(c.text)) for c in src]


def test_quality_report_corpus_clean_and_detects_problems():
    rep = quality_report(load_clauses())
    assert rep["clauses"] == 245 and not rep["duplicate_ids"] and not rep["numbering_gaps"]
    bad = lines_to_clauses(["1 Раздел", "    1.1 Текст с остав- шимся переносом.", "    1.3 Пропуск номера."], META)
    rep2 = quality_report(bad)
    assert rep2["residual_hyphens"] == ["T-01:1.1"] and rep2["numbering_gaps"]


def test_dedup_and_diff():
    cl = load_clauses()[:10]
    out, dropped = dedup_clauses(cl + cl)
    assert len(out) == 10 and len(dropped) == 10
    new = [c.model_copy(update={"text": c.text + " Изменено."}) if i == 2 else c for i, c in enumerate(cl[1:])]
    ch = {c.clause_id: c.status for c in diff_editions(cl, new)}
    assert ch == {cl[0].clause_id: "removed", cl[3].clause_id: "changed"}


def test_pdf_roundtrip():
    pytest.importorskip("reportlab")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from bimai.ingest import pdf_to_document
    from ch03.pdf_maker import FONT_CANDIDATES, make_pdf

    if not any(Path(p).exists() for p in FONT_CANDIDATES):
        pytest.skip("нет TTF-шрифта с кириллицей")
    out = Path(__file__).resolve().parents[1] / "runs" / "test"
    out.mkdir(parents=True, exist_ok=True)
    make_pdf(NORMS_DIR / "UN-04.md", out / "UN-04.pdf")
    doc = pdf_to_document(out / "UN-04.pdf")
    src = parse_norm_markdown((NORMS_DIR / "UN-04.md").read_text(encoding="utf-8"))
    exact = sum(normalize_text(a.text) == normalize_text(b.text) for a, b in zip(src, doc.clauses))
    assert len(doc.clauses) == len(src) and exact >= len(src) - 1
    assert doc.meta["doc_id"] == "UN-04" and doc.meta["status"] == "действует"
