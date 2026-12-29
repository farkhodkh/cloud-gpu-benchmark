# ch03/lab03_1_pdf_roundtrip.py
"""Лаба 03.1. PDF → пункты: верстаем учебный документ в «реалистичный» PDF и разбираем его обратно.

1. ch03/pdf_maker.py верстает UN-02 (и любой другой UN-*.md): колонтитулы, номера страниц, переносы, таблицы.
2. bimai.ingest.pdf_to_document извлекает текст (pypdf, layout), чистит его и режет на пункты.
3. Сравниваем с исходником по каждому пункту: точное совпадение и нечёткое (difflib ratio).
4. Экспортируем результат в формат корпуса и проверяем, что его читает bimai.corpus.parse_norm_markdown.

    python ch03/lab03_1_pdf_roundtrip.py            # UN-02
    python ch03/lab03_1_pdf_roundtrip.py UN-04      # другой документ
"""
import difflib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai import NORMS_DIR  # noqa: E402
from bimai.corpus import parse_norm_markdown  # noqa: E402
from bimai.ingest import normalize_text, pdf_to_document, to_markdown  # noqa: E402
from ch03.pdf_maker import make_pdf  # noqa: E402


def compare(src, parsed) -> dict:
    a = {c.clause_id: c for c in src}
    b = {c.clause_id: c for c in parsed}
    exact, ratios, worst = 0, [], []
    for cid, c in a.items():
        if cid not in b:
            ratios.append(0.0)
            worst.append((0.0, cid, "пункт не найден"))
            continue
        x, y = normalize_text(c.text), normalize_text(b[cid].text)
        r = difflib.SequenceMatcher(a=x, b=y, autojunk=False).ratio()
        ratios.append(r)
        exact += x == y
        sec_ok = c.section == b[cid].section
        if r < 1 or not sec_ok:
            worst.append((r, cid, "раздел!" if not sec_ok else ""))
    return {"source": len(a), "parsed": len(b), "extra": sorted(set(b) - set(a)), "exact": exact,
            "fuzzy95": sum(r >= 0.95 for r in ratios), "mean_ratio": sum(ratios) / len(ratios),
            "worst": sorted(worst)[:5]}


def main(doc_id: str = "UN-02") -> None:
    out = Path("runs/ch03")
    out.mkdir(parents=True, exist_ok=True)
    md_path = NORMS_DIR / f"{doc_id}.md"
    pdf_path = out / f"{doc_id}.pdf"
    stats = make_pdf(md_path, pdf_path)
    print(f"PDF: {pdf_path}, страниц {stats['pages']}, переносов слов {stats['hyphens']}")

    doc = pdf_to_document(pdf_path)
    print("метаданные:", doc.meta)
    print("журнал очистки:", doc.log)

    src = parse_norm_markdown(md_path.read_text(encoding="utf-8"))
    res = compare(src, doc.clauses)
    print(f"\nпунктов: исходник {res['source']}, разобрано {res['parsed']}, лишних {res['extra']}")
    print(f"точное совпадение текста: {res['exact']}/{res['source']} ({res['exact'] / res['source']:.0%})")
    print(f"нечёткое (ratio ≥ 0.95):  {res['fuzzy95']}/{res['source']}; средний ratio {res['mean_ratio']:.4f}")
    by_id = {c.clause_id: c for c in doc.clauses}
    src_id = {c.clause_id: c for c in src}
    for r, cid, note in res["worst"]:
        print(f"  п. {cid}: ratio {r:.3f} {note}")
        if cid in by_id:
            sm = difflib.SequenceMatcher(a=src_id[cid].text, b=by_id[cid].text, autojunk=False)
            for op, i1, i2, j1, j2 in sm.get_opcodes():
                if op != "equal":
                    print(f"     {op}: {src_id[cid].text[i1:i2]!r} → {by_id[cid].text[j1:j2]!r}")

    md = to_markdown(doc)
    md_out = out / f"{doc_id}.from_pdf.md"
    md_out.write_text(md, encoding="utf-8")
    back = parse_norm_markdown(md)
    print(f"\nэкспорт: {md_out} → parse_norm_markdown читает {len(back)} пунктов")
    print("пример пункта с таблицей:\n" + next(c.text for c in back if "|" in c.text))


if __name__ == "__main__":
    main(*sys.argv[1:])
