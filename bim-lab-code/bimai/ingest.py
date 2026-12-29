"""Загрузка норм из PDF / DOCX / HTML в пункты NormClause и экспорт в формат корпуса (гл. 03).

    from bimai.ingest import pdf_to_document, to_markdown, quality_report
    doc = pdf_to_document("СП_20.13330.2016.pdf")          # страницы → очистка → пункты
    Path("SP-20.md").write_text(to_markdown(doc))          # тот же формат, что UN-*.md
    print(quality_report(doc.clauses))

Конвейер:
    PDF ──pypdf (layout)──► страницы ──► удалить колонтитулы и номера страниц
        ──► строки ──► классификация: раздел / пункт / подпись таблицы / строка таблицы / текст
        ──► склейка переносов и строк абзаца ──► таблицы в markdown ──► NormClause
Регулярные выражения вынесены в IngestConfig: для настоящих СП их обычно приходится подстроить.
"""
from __future__ import annotations

import difflib
import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from .schemas import NormClause


# ---------------------------------------------------------------- настройки


@dataclass
class IngestConfig:
    # «5.2 Текст пункта…» — номер пункта в начале абзаца. Допускаем точку после номера: «5.2. Текст».
    clause_re: str = r"^(\d{1,2}(?:\.\d{1,3})+)\.?\s+(\S.*)$"
    # «5 Полезные нагрузки на перекрытия» — номер раздела и заголовок с заглавной буквы, без точки в конце.
    section_re: str = r"^(\d{1,2})\.?\s+([А-ЯЁA-Z][^|]{2,160}?)\s*$"
    table_caption_re: str = r"^Таблица\s+[\dА-ЯЁA-Z][\d.]*"
    continuation_re: str = r"^(?:Продолжение|Окончание)\s+таблицы\s+([\dА-ЯЁA-Z][\d.]*)"
    page_number_re: str = r"^(?:-\s*)?(?:стр\.?|страница|с\.)?\s*\d{1,4}(?:\s*из\s*\d{1,4})?(?:\s*-)?$"
    header_footer_min_share: float = 0.5   # строка на краю страницы, повторяющаяся на ≥ 50 % страниц, — колонтитул
    edge_lines: int = 2                    # сколько строк сверху и снизу страницы проверять на колонтитулы
    col_sep_re: str = r"\s{2,}"            # колонки таблицы в layout-тексте разделены двумя и более пробелами
    indent_min: int = 2                    # отступ ≥ 2 пробелов в начале строки — новый абзац («красная строка»)
    # Пустая строка закрывает абзац? В layout-тексте PDF пустые строки появляются и на стыке страниц
    # посреди абзаца, поэтому по умолчанию абзацы определяем только по красной строке.
    blank_line_breaks_paragraph: bool = False
    dehyphenate: bool = True               # склеивать «сочета-» + «ний»; выключите, если в тексте много «северо-западный»
    meta_patterns: dict[str, str] = field(default_factory=lambda: {
        "doc_id": r"^\s*((?:UN-\d{2})|(?:СП\s+\d+(?:\.\d+)+))\s*$",
        "edition": r"Редакция:?\s*(.+)$",
        "based_on": r"(?:по мотивам|Разработан по мотивам):?\s*(.+)$",
        "date": r"Дата введения:?\s*(\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}\.\d{4})",
        "status": r"Статус:?\s*(действует|заменён|заменен|отменён|отменен|проект)",
    })


@dataclass
class NormDocument:
    meta: dict[str, Any]
    clauses: list[NormClause]
    log: dict[str, Any] = field(default_factory=dict)       # что сделала очистка: удалённые строки, склейки


# ---------------------------------------------------------------- извлечение текста


def extract_pages(pdf_path: str | Path, mode: str = "layout") -> list[str]:
    """Текст страниц PDF. mode='layout' сохраняет отступы и колонки (нужно для таблиц), 'plain' — поток текста.
    Скан без текстового слоя даст пустые строки: такой PDF сначала прогоняют через OCR (гл. 03, теория)."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    return [p.extract_text(extraction_mode=mode) or "" for p in reader.pages]


def _norm_edge(line: str) -> str:
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", line.strip().lower()))


def remove_headers_footers(pages: list[str], cfg: IngestConfig = IngestConfig()) -> tuple[list[list[str]], list[str]]:
    """Убрать колонтитулы (повторяющиеся строки у краёв страницы) и номера страниц.
    Возвращает строки страниц и список удалённых шаблонов."""
    page_lines = [[ln.rstrip() for ln in p.splitlines()] for p in pages]
    edges = Counter()
    for lines in page_lines:
        ne = [ln for ln in lines if ln.strip()]
        for ln in set(ne[:cfg.edge_lines] + ne[-cfg.edge_lines:]):
            edges[_norm_edge(ln)] += 1
    n = max(1, len(pages))
    repeated = {k for k, c in edges.items() if c >= 2 and c / n >= cfg.header_footer_min_share}
    pnum = re.compile(cfg.page_number_re, re.I)
    out, removed = [], []
    for lines in page_lines:
        ne_idx = [i for i, ln in enumerate(lines) if ln.strip()]
        edge_idx = set(ne_idx[:cfg.edge_lines] + ne_idx[-cfg.edge_lines:])
        keep = []
        for i, ln in enumerate(lines):
            if i in edge_idx and (_norm_edge(ln) in repeated or pnum.match(ln.strip())):
                removed.append(re.sub(r"\s+", " ", ln.strip()))
                continue
            keep.append(ln)
        out.append(keep)
    return out, removed


def extract_meta(lines: list[str], cfg: IngestConfig = IngestConfig()) -> dict[str, Any]:
    """Метаданные с титульного листа: код документа, название (строка после кода), редакция, дата, статус."""
    meta: dict[str, Any] = {}
    pats = {k: re.compile(v, re.I) for k, v in cfg.meta_patterns.items()}
    clean = [ln.strip() for ln in lines if ln.strip()]
    for i, ln in enumerate(clean):
        for k, p in pats.items():
            if k not in meta and (m := p.search(ln)):
                meta[k] = m.group(1).strip()
                if k == "doc_id" and i + 1 < len(clean):
                    meta["title"] = clean[i + 1]
    if "status" in meta:
        meta["status"] = meta["status"].replace("заменен", "заменён").replace("отменен", "отменён")
    return meta


# ---------------------------------------------------------------- строки → пункты


def _ver(s: str) -> tuple[int, ...]:
    return tuple(int(x) for x in s.split("."))


def table_to_markdown(rows: list[list[str]]) -> str:
    ncol = max(len(r) for r in rows)
    rows = [r + [""] * (ncol - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * ncol]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def join_wrapped(lines: list[str], log: Counter | None = None, dehyphenate: bool = True) -> str:
    """Склеить строки одного абзаца. «сочета-» + «ний» → «сочетаний» (перенос), иначе через пробел."""
    text = ""
    for ln in lines:
        ln = ln.strip().replace("­", "")               # мягкий перенос (soft hyphen) просто удаляем
        if not text:
            text = ln
        elif dehyphenate and re.search(r"[А-Яа-яЁёA-Za-z]-$", text) and re.match(r"[а-яёa-z]", ln):
            text = text[:-1] + ln
            if log is not None:
                log["hyphen_joins"] += 1
        else:
            text = f"{text} {ln}"
            if log is not None:
                log["line_joins"] += 1
    return re.sub(r"[ \t]+", " ", text).strip()


def lines_to_clauses(lines: list[str], meta: dict[str, Any], cfg: IngestConfig = IngestConfig(),
                     log: Counter | None = None) -> list[NormClause]:
    """Разобрать очищенные строки документа на разделы и пункты.

    Защита от ложных срабатываний: номер раздела должен расти, а номер пункта — начинаться с номера
    текущего раздела и быть больше предыдущего. Так строка «1.4 кПа …», попавшая в начало строки
    при переносе, не станет новым пунктом."""
    log = log if log is not None else Counter()
    re_clause, re_section = re.compile(cfg.clause_re), re.compile(cfg.section_re)
    re_caption, re_cont = re.compile(cfg.table_caption_re), re.compile(cfg.continuation_re, re.I)
    re_sep = re.compile(cfg.col_sep_re)

    clauses: list[NormClause] = []
    section, sec_no, clause_id = "", 0, None
    blocks: list[tuple[str, Any]] = []           # ('para', [строки]) | ('table', [[ячейки]])
    in_table = False
    last_table: list[list[str]] | None = None

    def flush_clause() -> None:
        if clause_id is None:
            return
        parts = []
        for kind, val in blocks:
            if kind == "para" and val:
                parts.append(join_wrapped(val, log, cfg.dehyphenate))
            elif kind == "table" and val:
                parts.append(table_to_markdown(val))
                log["tables"] += 1
        clauses.append(NormClause(
            doc_id=meta.get("doc_id", "DOC"), doc_title=meta.get("title", ""), section=section,
            clause_id=clause_id, text="\n\n".join(p for p in parts if p),
            edition=str(meta.get("edition", "")), based_on=str(meta.get("based_on", "")),
        ))

    def cells(ln: str) -> list[str]:
        return [c for c in re_sep.split(ln.strip()) if c]

    for raw in lines:
        s = raw.strip()
        if not s:
            if cfg.blank_line_breaks_paragraph and blocks and blocks[-1][0] == "para" and blocks[-1][1]:
                blocks.append(("para", []))              # пустая строка закрывает абзац
            continue
        indent = len(raw) - len(raw.lstrip(" "))

        # --- продолжение таблицы на новой странице
        if m := re_cont.match(s):
            in_table = True
            log["table_continuations"] += 1
            continue
        # --- заголовок раздела (без отступа, номер растёт)
        if (indent < cfg.indent_min and (m := re_section.match(s)) and not re_clause.match(s)
                and int(m.group(1)) > sec_no and len(cells(s)) == 1):
            flush_clause()
            section, sec_no, clause_id, blocks, in_table = f"{m.group(1)} {m.group(2).strip()}", int(m.group(1)), None, [], False
            continue
        # --- начало пункта
        if (m := re_clause.match(s)) and m.group(1).split(".")[0] == str(sec_no) and \
                (clause_id is None or _ver(m.group(1)) > _ver(clause_id)) and len(cells(s)) == 1:
            flush_clause()
            clause_id, blocks, in_table = m.group(1), [("para", [m.group(2)])], False
            continue
        if clause_id is None:
            continue                                     # текст до первого пункта (титул, оглавление)
        # --- подпись таблицы: отдельный абзац, дальше ждём строки таблицы
        if re_caption.match(s):
            blocks += [("para", [s]), ("table", [])]
            last_table, in_table = blocks[-1][1], True
            continue
        row = cells(s)
        if in_table and len(row) >= 2:
            if last_table and row == last_table[0]:
                log["repeated_headers"] += 1             # повтор шапки на новой странице — пропускаем
                continue
            last_table.append(row)
            continue
        if len(row) >= 2 and not in_table:
            # таблица без подписи: начинаем, если строка «многоколоночная»
            blocks.append(("table", [row]))
            last_table, in_table = blocks[-1][1], True
            continue
        in_table = False
        if indent >= cfg.indent_min or not blocks or blocks[-1][0] != "para":
            blocks.append(("para", [s]))                 # красная строка — новый абзац
        else:
            blocks[-1][1].append(s)
    flush_clause()
    return clauses


def pdf_to_document(pdf_path: str | Path, cfg: IngestConfig = IngestConfig(),
                    meta_override: dict[str, Any] | None = None) -> NormDocument:
    """PDF → NormDocument (метаданные + пункты + журнал очистки)."""
    pages = extract_pages(pdf_path, "layout")
    page_lines, removed = remove_headers_footers(pages, cfg)
    meta = extract_meta(page_lines[0] if page_lines else [], cfg)
    meta.update(meta_override or {})
    meta.setdefault("source", Path(pdf_path).name)
    log: Counter = Counter()
    lines = [ln for pl in page_lines for ln in pl]
    clauses = lines_to_clauses(lines, meta, cfg, log)
    return NormDocument(meta, clauses, {
        "pages": len(pages), "empty_pages": sum(1 for p in pages if not p.strip()),
        "removed_lines": len(removed), "removed_examples": sorted(set(removed))[:4], **log,
    })


# ---------------------------------------------------------------- DOCX и HTML → те же строки


def docx_to_lines(path: str | Path) -> list[str]:
    """DOCX → строки в том же виде, что layout-текст PDF: абзац с отступом, ячейки таблиц через 3 пробела.
    Требует python-docx (pip install python-docx). Порядок абзацев и таблиц сохраняется."""
    import docx

    lines: list[str] = []
    for block in docx.Document(str(path)).iter_inner_content():
        if isinstance(block, docx.table.Table):
            lines.append("")
            for r in block.rows:
                lines.append("   ".join(c.text.strip() for c in r.cells))
            lines.append("")
        else:
            t = block.text.strip()
            if not t:
                continue
            is_heading = block.style is not None and block.style.name.lower().startswith(("heading", "title"))
            lines.append(t if is_heading or re.match(r"^Таблица\s", t) else "    " + t)
    return lines


class _HTMLLines(HTMLParser):
    BLOCK = {"p", "h1", "h2", "h3", "h4", "li", "div"}

    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []
        self.buf: list[str] = []
        self.row: list[str] | None = None
        self.cell: list[str] | None = None
        self.tag = ""

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif tag in ("td", "th"):
            self.cell = []
        elif tag in self.BLOCK:
            self.buf, self.tag = [], tag
        elif tag == "br" and self.cell is None:
            self.buf.append(" ")

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.row is not None and self.cell is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.lines.append("   ".join(self.row))
            self.row = None
        elif tag == "table":
            self.lines.append("")
        elif tag in self.BLOCK and self.buf:
            t = " ".join("".join(self.buf).split())
            if t:
                heading = tag.startswith("h") or t.startswith("Таблица")
                self.lines.append(t if heading else "    " + t)
            self.buf = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)
        else:
            self.buf.append(data)


def html_to_lines(html: str) -> list[str]:
    """HTML (например, страница нормы с сайта) → строки для lines_to_clauses. Только стандартная библиотека."""
    p = _HTMLLines()
    p.feed(html)
    return p.lines


# ---------------------------------------------------------------- экспорт в формат корпуса


def to_markdown(doc: NormDocument) -> str:
    """NormDocument → markdown в формате data/norms/README.md (его читает bimai.corpus.parse_norm_markdown)."""
    import yaml

    m = doc.meta
    front = {k: m[k] for k in ("doc_id", "title", "edition", "based_on", "date", "status", "source") if m.get(k)}
    out = ["---", yaml.safe_dump(front, allow_unicode=True, sort_keys=False).strip(), "---", ""]
    section = None
    for c in doc.clauses:
        if c.section != section:
            out += [f"# {c.section}", ""]
            section = c.section
        text = re.sub(r"^(#{1,2} )", r"\\\1", c.text, flags=re.M)   # строка не должна начинаться с '# '
        out += [f"## {c.clause_id}", text, ""]
    return "\n".join(out)


# ---------------------------------------------------------------- проверки качества


def normalize_text(s: str) -> str:
    """Для сравнения текстов: схлопнуть пробелы, убрать пробелы вокруг '|' в таблицах, «ё» → «е»."""
    s = s.replace("ё", "е").replace("Ё", "Е")
    s = re.sub(r"\s*\|\s*", "|", s)
    s = re.sub(r"\|-+(?=\|)", "|---", s)
    return re.sub(r"\s+", " ", s).strip()


def _shingles(s: str, n: int = 3) -> set[tuple[str, ...]]:
    w = re.findall(r"\w+", s.lower())
    return {tuple(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def near_duplicates(clauses: list[NormClause], threshold: float = 0.7) -> list[tuple[str, str, float]]:
    """Пары пунктов с похожим текстом (Жаккар по триграммам слов). Находит общие шаблонные пункты
    и одинаковые пункты в разных редакциях."""
    sh = [_shingles(c.text) for c in clauses]
    out = []
    for i in range(len(clauses)):
        for j in range(i + 1, len(clauses)):
            a, b = sh[i], sh[j]
            jac = len(a & b) / max(1, len(a | b))
            if jac >= threshold:
                out.append((f"{clauses[i].doc_id}:{clauses[i].clause_id}",
                            f"{clauses[j].doc_id}:{clauses[j].clause_id}", round(jac, 3)))
    return out


def quality_report(clauses: list[NormClause], min_len: int = 40, max_len: int = 3000) -> dict[str, Any]:
    """Автоматические проверки корпуса. Пустой список в поле — проверка пройдена."""
    rep: dict[str, Any] = {"clauses": len(clauses), "documents": len({c.doc_id for c in clauses})}
    keys = Counter((c.doc_id, c.clause_id) for c in clauses)
    rep["duplicate_ids"] = [f"{d}:{k}" for (d, k), n in keys.items() if n > 1]
    rep["empty"] = [f"{c.doc_id}:{c.clause_id}" for c in clauses if not c.text.strip()]
    rep["too_short"] = [f"{c.doc_id}:{c.clause_id}" for c in clauses if 0 < len(c.text) < min_len]
    rep["too_long"] = [f"{c.doc_id}:{c.clause_id}" for c in clauses if len(c.text) > max_len]
    rep["no_section"] = [f"{c.doc_id}:{c.clause_id}" for c in clauses if not c.section]
    gaps, prev = [], {}
    for c in clauses:
        parts = _ver(c.clause_id)
        p = prev.get((c.doc_id, parts[:-1]))
        if p is not None and parts[-1] != p + 1:
            gaps.append(f"{c.doc_id}: {'.'.join(map(str, parts[:-1]))}.{p} → {c.clause_id}")
        if p is None and parts[-1] != 1:
            gaps.append(f"{c.doc_id}: начало раздела с {c.clause_id}")
        prev[(c.doc_id, parts[:-1])] = parts[-1]
    rep["numbering_gaps"] = gaps
    rep["residual_hyphens"] = [f"{c.doc_id}:{c.clause_id}" for c in clauses
                               if re.search(r"[а-яё]- [а-яё]", c.text)]
    rep["page_artifacts"] = [f"{c.doc_id}:{c.clause_id}" for c in clauses
                             if re.search(r"(?i)\bстр\.\s*\d|Учебный документ NormaBIM|\f", c.text)]
    bad_tables = []
    for c in clauses:
        for tbl in re.findall(r"(?:^\|.*\|$\n?)+", c.text, flags=re.M):
            widths = {r.count("|") for r in tbl.strip().splitlines()}
            if len(widths) > 1:
                bad_tables.append(f"{c.doc_id}:{c.clause_id}")
    rep["ragged_tables"] = bad_tables
    rep["bad_chars"] = [f"{c.doc_id}:{c.clause_id}" for c in clauses if re.search(r"[�\x00-\x08]", c.text)]
    rep["near_duplicates"] = near_duplicates(clauses)
    lens = [len(c.text) for c in clauses] or [0]
    rep["length_chars"] = {"min": min(lens), "median": sorted(lens)[len(lens) // 2], "max": max(lens)}
    return rep


def text_hash(s: str) -> str:
    return hashlib.sha256(normalize_text(s).encode("utf-8")).hexdigest()[:16]


def dedup_clauses(clauses: list[NormClause]) -> tuple[list[NormClause], list[str]]:
    """Убрать точные дубли (тот же документ+пункт и тот же нормализованный текст), например при повторной загрузке."""
    seen, out, dropped = set(), [], []
    for c in clauses:
        k = (c.doc_id, c.clause_id, text_hash(c.text))
        if k in seen:
            dropped.append(f"{c.doc_id}:{c.clause_id}")
            continue
        seen.add(k)
        out.append(c)
    return out, dropped


# ---------------------------------------------------------------- редакции


@dataclass
class ClauseChange:
    clause_id: str
    status: str             # added | removed | changed
    similarity: float
    diff: str = ""


def word_diff(a: str, b: str, max_items: int = 6) -> str:
    """Короткий пословный дифф: [-было-] {+стало+}."""
    wa, wb = a.split(), b.split()
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=wa, b=wb, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        old, new = " ".join(wa[i1:i2]), " ".join(wb[j1:j2])
        out.append((f"[-{old}-]" if old else "") + (f"{{+{new}+}}" if new else ""))
    more = f" … ещё {len(out) - max_items}" if len(out) > max_items else ""
    return "; ".join(out[:max_items]) + more


def diff_editions(old: list[NormClause], new: list[NormClause]) -> list[ClauseChange]:
    """Сравнить две редакции документа по номерам пунктов. Пункты без изменений не возвращаются."""
    a = {c.clause_id: c.text for c in old}
    b = {c.clause_id: c.text for c in new}
    out = []
    for cid in sorted(set(a) | set(b), key=_ver):
        if cid not in b:
            out.append(ClauseChange(cid, "removed", 0.0))
        elif cid not in a:
            out.append(ClauseChange(cid, "added", 0.0))
        elif normalize_text(a[cid]) != normalize_text(b[cid]):
            r = difflib.SequenceMatcher(a=a[cid], b=b[cid], autojunk=False).ratio()
            out.append(ClauseChange(cid, "changed", round(r, 3), word_diff(a[cid], b[cid])))
    return out
