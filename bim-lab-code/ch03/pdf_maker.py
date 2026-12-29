# ch03/pdf_maker.py
"""Генератор «реалистичного» PDF из учебного документа UN-*.md (для лаб 03.1–03.3).

Имитирует то, что ломает извлечение текста из настоящих СП: колонтитулы на каждой странице, номера страниц,
переносы слов со знаком «-» на концах строк, таблицы с сеткой, перенос таблицы на следующую страницу
(«Продолжение таблицы …» с повтором шапки), титульный лист с метаданными.
Верстаем сами на reportlab.pdfgen.canvas, чтобы точно знать, что лежит в PDF.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

# Шрифт с кириллицей: встроенные шрифты reportlab (Helvetica, Times) кириллицу не содержат.
FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",               # macOS
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",            # Debian/Ubuntu: apt install fonts-dejavu-core
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",                     # Fedora
    "C:/Windows/Fonts/arial.ttf",
]
W, H = A4
LEFT, RIGHT, TOP, BOTTOM = 60, W - 55, H - 70, 70
VOWELS = set("аеёиоуыэюяaeiouy")


def register_font() -> str:
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            pdfmetrics.registerFont(TTFont("Body", p))
            return "Body"
    raise SystemExit("Не найден TTF-шрифт с кириллицей. Установите DejaVu (fonts-dejavu-core) "
                     "или допишите путь в FONT_CANDIDATES.")


def split_md(md: str) -> tuple[dict, list[tuple[str, str]]]:
    """UN-*.md → (метаданные, блоки). Блок: ('section', текст) | ('clause', '5.2 текст...') | ('table', md)."""
    m = re.match(r"^---\n(.*?)\n---\n", md, re.S)
    meta, body = yaml.safe_load(m.group(1)), md[m.end():]
    blocks: list[tuple[str, str]] = []
    cur_id, para, table = None, [], []

    def flush_para():
        nonlocal para, cur_id
        if para:
            txt = " ".join(para)
            if cur_id:                       # номер пункта ставим в начало первого абзаца, как в СП
                txt, cur_id = f"{cur_id} {txt}", None
            blocks.append(("para", txt))
            para = []

    def flush_table():
        nonlocal table
        if table:
            blocks.append(("table", "\n".join(table)))
            table = []

    for line in body.splitlines():
        if line.startswith("# "):
            flush_para(); flush_table()
            blocks.append(("section", line[2:].strip()))
        elif line.startswith("## "):
            flush_para(); flush_table()
            cur_id = line[3:].strip()
        elif line.startswith("|"):
            flush_para()
            table.append(line)
        elif not line.strip():
            flush_para(); flush_table()
        else:
            flush_table()
            para.append(line.strip())
    flush_para(); flush_table()
    return meta, blocks


class Writer:
    def __init__(self, path: Path, meta: dict, font: str, size: float = 10.5):
        self.c = canvas.Canvas(str(path), pagesize=A4)
        self.c.setTitle(f"{meta['doc_id']} {meta['title']}")
        self.c.setAuthor("NormaBIM (учебный)")
        self.meta, self.font, self.size = meta, font, size
        self.lead = size * 1.45
        self.page = 0
        self.y = TOP
        self.hyphens = 0

    def width(self, s: str, size: float | None = None) -> float:
        return pdfmetrics.stringWidth(s, self.font, size or self.size)

    # ---- страницы и колонтитулы
    def new_page(self) -> None:
        if self.page:
            self.c.showPage()
        self.page += 1
        self.y = TOP
        if self.page > 1:                                   # титульный лист без колонтитулов
            c = self.c
            c.setFont(self.font, 8.5)
            c.drawString(LEFT, H - 40, f"{self.meta['doc_id']} {self.meta['title']}")
            c.drawRightString(RIGHT, H - 40, f"Редакция {self.meta.get('edition', '')}")
            c.line(LEFT, H - 45, RIGHT, H - 45)
            c.line(LEFT, 50, RIGHT, 50)
            c.drawString(LEFT, 38, "Учебный документ NormaBIM. Не является официальным изданием")
            c.drawRightString(RIGHT, 38, f"{self.page}")    # номер страницы

    def need(self, h: float) -> None:
        if self.y - h < BOTTOM:
            self.new_page()

    # ---- текст с переносами
    def hyphenate(self, word: str, room: float) -> tuple[str, str] | None:
        """Разрыв слова «по слогам» (упрощённо: после гласной, части ≥ 2 букв) так, чтобы 'начало-' влезло."""
        best = None
        for i in range(2, len(word) - 2):
            if word[i - 1].lower() in VOWELS and word[:i].isalpha() and word[i:].isalpha():
                if self.width(word[:i] + "-") <= room:
                    best = i
        return (word[:best] + "-", word[best:]) if best else None

    def wrap(self, text: str, width: float, indent: float = 0) -> list[str]:
        lines, cur = [], ""
        words = text.split()
        while words:
            w = words.pop(0)
            cand = f"{cur} {w}" if cur else w
            limit = width - (indent if not lines else 0)
            if self.width(cand) <= limit:
                cur = cand
                continue
            room = limit - self.width(cur + " ") if cur else limit
            parts = self.hyphenate(w, room) if len(w) >= 7 else None
            if parts:
                lines.append(f"{cur} {parts[0]}" if cur else parts[0])
                self.hyphens += 1
                words.insert(0, parts[1])
                cur = ""
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return lines

    def paragraph(self, text: str, size: float | None = None, indent: float = 18, gap: float = 4) -> None:
        size = size or self.size
        for i, line in enumerate(self.wrap(text, RIGHT - LEFT, indent)):
            self.need(self.lead)
            self.c.setFont(self.font, size)
            self.c.drawString(LEFT + (indent if i == 0 else 0), self.y - size, line)
            self.y -= self.lead
        self.y -= gap

    # ---- таблицы
    def table(self, md: str, caption: str | None) -> None:
        rows = [[c.strip() for c in r.strip().strip("|").split("|")] for r in md.splitlines()]
        rows = [r for r in rows if not all(re.fullmatch(r":?-+:?", c) for c in r)]
        head, body = rows[0], rows[1:]
        ncol, fs = len(head), self.size - 1
        avail = RIGHT - LEFT
        natural = [max(pdfmetrics.stringWidth(r[j], self.font, fs) for r in rows) + 10 for j in range(ncol)]
        scale = min(1.0, avail / sum(natural))
        colw = [w * scale for w in natural]
        if sum(colw) < avail and ncol > 1:                   # первая колонка забирает свободное место
            colw[0] += avail - sum(colw)
        rh = fs * 1.9

        def draw_row(r: list[str]) -> None:
            x = LEFT
            self.c.setFont(self.font, fs)
            for j, cell in enumerate(r):
                txt = cell
                while pdfmetrics.stringWidth(txt, self.font, fs) > colw[j] - 6 and len(txt) > 3:
                    fs_local = fs * (colw[j] - 6) / pdfmetrics.stringWidth(txt, self.font, fs)
                    self.c.setFont(self.font, max(6.0, fs_local))
                    break
                self.c.drawString(x + 4, self.y - rh + 5, txt)
                self.c.setFont(self.font, fs)
                self.c.rect(x, self.y - rh, colw[j], rh)
                x += colw[j]
            self.y -= rh

        self.need(self.lead + 2 * rh)
        if caption:
            self.paragraph(caption, indent=0, gap=2)
        draw_row(head)
        for r in body:
            if self.y - rh < BOTTOM:                         # таблица не влезла — продолжаем на новой странице
                self.new_page()
                if caption:
                    self.paragraph(f"Продолжение таблицы {caption.split()[1]}", indent=0, gap=2)
                draw_row(head)
            draw_row(r)
        self.y -= 8


def make_pdf(md_path: Path, pdf_path: Path, date: str = "2026-01-01", status: str = "действует",
             body_size: float = 10.5) -> dict:
    """Сверстать UN-*.md в PDF. Возвращает статистику (страниц, переносов)."""
    font = register_font()
    meta, blocks = split_md(Path(md_path).read_text(encoding="utf-8"))
    w = Writer(Path(pdf_path), meta, font, body_size)
    w.new_page()
    w.y = H - 250                                            # титульный лист
    w.paragraph(meta["doc_id"], size=20, indent=0, gap=10)
    w.paragraph(meta["title"], size=14, indent=0, gap=30)
    for line in (f"Редакция: {meta.get('edition', '')}", f"Разработан по мотивам: {meta.get('based_on', '')}",
                 f"Дата введения: {date}", f"Статус: {status}"):
        w.paragraph(line, size=11, indent=0, gap=2)
    w.new_page()
    pending_caption = None
    for kind, text in blocks:
        if kind == "section":
            w.need(3 * w.lead)
            w.y -= 6
            w.paragraph(text, size=w.size + 2, indent=0, gap=6)
        elif kind == "para" and re.match(r"^Таблица \d", text):
            pending_caption = text                           # подпись таблицы рисуем вместе с таблицей
        elif kind == "para":
            w.paragraph(text)
        elif kind == "table":
            w.table(text, pending_caption)
            pending_caption = None
    w.c.save()
    return {"pages": w.page, "hyphens": w.hyphens, "blocks": len(blocks)}
