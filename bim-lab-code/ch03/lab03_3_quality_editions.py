# ch03/lab03_3_quality_editions.py
"""Лаба 03.3. Отчёт о качестве корпуса, дедупликация и сравнение редакций.

1. quality_report по всему корпусу UN-01…UN-09: нумерация, длины, рваные таблицы, почти-дубли.
2. Повторная загрузка того же корпуса → dedup_clauses убирает точные дубли.
3. Делаем «новую редакцию» UN-02 (учебная-2027): меняем таблицу, текст пункта, удаляем и добавляем пункты.
   Обе редакции проходят полный путь md → PDF → ingest, затем diff_editions показывает изменённые пункты.
4. Реестр редакций: у старой статус «заменён», в индекс попадает только действующая.

    python ch03/lab03_3_quality_editions.py
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai import NORMS_DIR  # noqa: E402
from bimai.corpus import load_clauses  # noqa: E402
from bimai.ingest import dedup_clauses, diff_editions, pdf_to_document, quality_report  # noqa: E402
from ch03.pdf_maker import make_pdf  # noqa: E402

OUT = Path("runs/ch03")


def make_new_edition(src: Path, dst: Path) -> None:
    md = src.read_text(encoding="utf-8")
    edits = [
        ('edition: "учебная-2026"', 'edition: "учебная-2027"'),
        ("| Балконы и лоджии | 2.0 |", "| Балконы и лоджии | 4.0 |"),                       # изменили значение в таблице
        ("предельный прогиб в учебных расчётах принимают L/200", "предельный прогиб в учебных расчётах принимают L/250"),
        ("в учебных расчётах NormaBIM снеговые мешки не рассматриваются.",
         "в учебных расчётах NormaBIM снеговые мешки учитывают коэффициентом μ = 2.0 у парапетов высотой более 0.6 м."),
    ]
    for a, b in edits:
        assert a in md, a
        md = md.replace(a, b)
    md = re.sub(r"## 5\.4\n.*?\n\n", "", md, flags=re.S)                                      # пункт 5.4 исключён
    md = md.replace("# 7 Ветровые нагрузки", "## 6.6\nДля покрытий с уклоном более 60° снеговую нагрузку "
                    "допускается не учитывать (μ = 0).\n\n# 7 Ветровые нагрузки")                 # новый пункт 6.6
    dst.write_text(md, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    clauses = load_clauses()
    rep = quality_report(clauses)
    print("=== Отчёт о качестве корпуса UN-01…UN-09 ===")
    for k, v in rep.items():
        if k == "near_duplicates":
            continue
        print(f"{k:18s} {v if not isinstance(v, list) else (v or 'OK')}")
    nd = rep["near_duplicates"]
    print(f"near_duplicates    {len(nd)} пар с Жаккаром ≥ 0.7, например: {nd[:3]}")
    print("  в каких пунктах:", sorted({x.split(':')[1] for a, b, _ in nd for x in (a, b)}))

    both, dropped = dedup_clauses(clauses + clauses)
    print(f"\nдвойная загрузка: {len(clauses) * 2} пунктов → после dedup {len(both)}, удалено {len(dropped)}")

    old_md, new_md = NORMS_DIR / "UN-02.md", OUT / "UN-02_2027.md"
    make_new_edition(old_md, new_md)
    make_pdf(old_md, OUT / "UN-02_2026.pdf", date="2026-01-01", status="заменён")
    make_pdf(new_md, OUT / "UN-02_2027.pdf", date="2027-03-01", status="действует")
    old = pdf_to_document(OUT / "UN-02_2026.pdf")
    new = pdf_to_document(OUT / "UN-02_2027.pdf")
    print(f"\n=== {old.meta['doc_id']}: {old.meta['edition']} ({old.meta['status']}) → "
          f"{new.meta['edition']} ({new.meta['status']}, с {new.meta['date']}) ===")
    changes = diff_editions(old.clauses, new.clauses)
    for ch in changes:
        print(f"  п. {ch.clause_id:5s} {ch.status:8s} sim={ch.similarity:.3f} {ch.diff}")
    print(f"без изменений: {len(old.clauses) - sum(c.status != 'added' for c in changes)} пунктов")

    # Реестр редакций: (doc_id, edition) → метаданные; индексируем только «действует»
    registry = [old.meta, new.meta]
    active = [m for m in registry if m.get("status") == "действует"]
    print("\nреестр:", [(m["doc_id"], m["edition"], m["status"]) for m in registry])
    print("в индекс идёт:", [(m["doc_id"], m["edition"]) for m in active])
    (OUT / "quality_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
