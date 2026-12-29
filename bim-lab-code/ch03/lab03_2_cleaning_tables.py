# ch03/lab03_2_cleaning_tables.py
"""Лаба 03.2. Очистка и таблицы: что даёт каждый шаг. Плюс DOCX и HTML через тот же разборщик.

Часть 1 (абляция). UN-02 верстаем кеглем 11.5 — две таблицы переезжают на следующую страницу
(«Продолжение таблицы …» с повтором шапки). Разбираем PDF пятью способами, выключая шаги по одному,
и меряем: точные пункты, пункты с таблицами, следы мусора по quality_report.
Часть 2. Тот же документ UN-08 как DOCX (python-docx) и HTML → lines_to_clauses → сверка с исходником.

    python ch03/lab03_2_cleaning_tables.py
"""
import difflib
import html
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai import NORMS_DIR  # noqa: E402
from bimai.corpus import parse_norm_markdown  # noqa: E402
from bimai.ingest import (IngestConfig, docx_to_lines, extract_meta, extract_pages, html_to_lines,  # noqa: E402
                          lines_to_clauses, normalize_text, quality_report, remove_headers_footers)
from ch03.pdf_maker import make_pdf, split_md  # noqa: E402

OUT = Path("runs/ch03")


def score(src, parsed) -> dict:
    b = {c.clause_id: c.text for c in parsed}
    exact = tbl_total = tbl_ok = 0
    ratios = []
    for c in src:
        x, y = normalize_text(c.text), normalize_text(b.get(c.clause_id, ""))
        exact += x == y
        ratios.append(difflib.SequenceMatcher(a=x, b=y, autojunk=False).ratio())
        if "|" in c.text:
            tbl_total += 1
            tbl_ok += x == y
    q = quality_report(parsed)
    return {"n": len(parsed), "exact": exact, "ratio": sum(ratios) / len(ratios), "tables": f"{tbl_ok}/{tbl_total}",
            "hyph": len(q["residual_hyphens"]), "artifacts": len(q["page_artifacts"]), "ragged": len(q["ragged_tables"])}


def run_pdf(pdf: Path, mode: str, strip_edges: bool, cfg: IngestConfig) -> list:
    pages = extract_pages(pdf, mode)
    if strip_edges:
        page_lines, _ = remove_headers_footers(pages, cfg)
    else:
        page_lines = [p.splitlines() for p in pages]
    meta = extract_meta(page_lines[0], cfg)
    return lines_to_clauses([ln for pl in page_lines for ln in pl], meta, cfg, Counter())


def ablation() -> None:
    md_path = NORMS_DIR / "UN-02.md"
    pdf = OUT / "UN-02_11pt.pdf"
    st = make_pdf(md_path, pdf, body_size=11.5)
    src = parse_norm_markdown(md_path.read_text(encoding="utf-8"))
    print(f"PDF {pdf}: {st['pages']} стр., переносов {st['hyphens']}; пунктов в исходнике {len(src)}\n")

    pages = extract_pages(pdf, "plain")
    print("--- plain, начало стр. 2 (колонтитулы попали в середину потока, порядок отрисовки!) ---")
    print("\n".join(pages[1].splitlines()[:4]))
    lay = extract_pages(pdf, "layout")
    i = next(k for k, p in enumerate(lay) if "Продолжение таблицы" in p)
    lines = lay[i].splitlines()
    j = next(k for k, ln in enumerate(lines) if "Продолжение" in ln)
    print(f"--- layout, стр. {i + 1}: перенос таблицы ---")
    print("\n".join(ln.rstrip() for ln in lines[max(0, j - 1):j + 4]))

    off = r"(?!x)x"                                              # регулярка, которая ничего не находит
    raw = IngestConfig(dehyphenate=False, continuation_re=off)
    variants = [                                                 # шаги включаются накопительно
        ("1 plain, без очистки", "plain", False, raw),
        ("2 layout, без очистки", "layout", False, raw),
        ("3 + колонтитулы", "layout", True, raw),
        ("4 + переносы", "layout", True, IngestConfig(continuation_re=off)),
        ("5 + продолж. таблиц", "layout", True, IngestConfig()),
    ]
    print(f"\n{'вариант':24s} {'пунктов':>7s} {'точно':>6s} {'ratio':>7s} {'таблицы':>8s} {'перенос':>8s} {'мусор':>6s} {'рваные':>7s}")
    for name, mode, strip, cfg in variants:
        r = score(src, run_pdf(pdf, mode, strip, cfg))
        print(f"{name:24s} {r['n']:7d} {r['exact']:6d} {r['ratio']:7.3f} {r['tables']:>8s} {r['hyph']:8d} "
              f"{r['artifacts']:6d} {r['ragged']:7d}")


def build_docx(md_path: Path, path: Path) -> None:
    import docx

    meta, blocks = split_md(md_path.read_text(encoding="utf-8"))
    d = docx.Document()
    d.add_heading(meta["doc_id"], level=0)
    d.add_paragraph(meta["title"], style="Title")
    for kind, text in blocks:
        if kind == "section":
            d.add_heading(text, level=1)
        elif kind == "table":
            rows = [[c.strip() for c in r.strip().strip("|").split("|")] for r in text.splitlines()]
            rows = [r for r in rows if not set("".join(r)) <= set("-:")]
            t = d.add_table(rows=len(rows), cols=len(rows[0]))
            for i, r in enumerate(rows):
                for j, cell in enumerate(r):
                    t.cell(i, j).text = cell
        else:
            d.add_paragraph(text)
    d.save(str(path))


def build_html(md_path: Path) -> str:
    meta, blocks = split_md(md_path.read_text(encoding="utf-8"))
    parts = [f"<html><body><h1>{meta['doc_id']}</h1><p class='title'>{html.escape(meta['title'])}</p>"]
    for kind, text in blocks:
        if kind == "section":
            parts.append(f"<h2>{html.escape(text)}</h2>")
        elif kind == "table":
            rows = [[c.strip() for c in r.strip().strip("|").split("|")] for r in text.splitlines()]
            rows = [r for r in rows if not set("".join(r)) <= set("-:")]
            trs = "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in rows)
            parts.append(f"<table>{trs}</table>")
        else:
            parts.append(f"<p>{html.escape(text)}</p>")
    return "\n".join(parts + ["</body></html>"])


def other_formats() -> None:
    md_path = NORMS_DIR / "UN-08.md"
    src = parse_norm_markdown(md_path.read_text(encoding="utf-8"))
    meta = {"doc_id": "UN-08", "title": src[0].doc_title, "edition": src[0].edition, "based_on": src[0].based_on}
    docx_path = OUT / "UN-08.docx"
    build_docx(md_path, docx_path)
    html_path = OUT / "UN-08.html"
    html_path.write_text(build_html(md_path), encoding="utf-8")
    print(f"\n{'формат':8s} {'пунктов':>7s} {'точно':>6s} {'таблицы':>8s}")
    for name, lines in (("DOCX", docx_to_lines(docx_path)),
                        ("HTML", html_to_lines(html_path.read_text(encoding="utf-8")))):
        r = score(src, lines_to_clauses(lines, meta))
        print(f"{name:8s} {r['n']:7d} {r['exact']:6d} {r['tables']:>8s}")
    print("DOCX → строки:", [ln[:60] for ln in docx_to_lines(docx_path)[2:5]])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    ablation()
    other_formats()
