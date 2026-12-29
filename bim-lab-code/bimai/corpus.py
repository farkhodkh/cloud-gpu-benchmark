"""Загрузка учебного корпуса норм (формат описан в data/norms/README.md)."""
from __future__ import annotations

import re
from pathlib import Path

import yaml

from . import NORMS_DIR
from .schemas import NormClause

_FRONT = re.compile(r"^---\n(.*?)\n---\n", re.S)
_SECTION = re.compile(r"^# (.+)$")
_CLAUSE = re.compile(r"^## (\d+(?:\.\d+)+)\s*$")


def parse_norm_markdown(text: str) -> list[NormClause]:
    m = _FRONT.match(text)
    if not m:
        raise ValueError("нет front matter (--- ... ---)")
    meta = yaml.safe_load(m.group(1))
    body = text[m.end():]
    clauses: list[NormClause] = []
    section, clause_id, buf = "", None, []

    def flush() -> None:
        if clause_id is not None:
            clauses.append(NormClause(
                doc_id=meta["doc_id"], doc_title=meta["title"], section=section,
                clause_id=clause_id, text="\n".join(buf).strip(),
                edition=str(meta.get("edition", "")), based_on=str(meta.get("based_on", "")),
            ))

    for line in body.splitlines():
        if s := _SECTION.match(line):
            flush(); clause_id, buf = None, []
            section = s.group(1).strip()
        elif c := _CLAUSE.match(line):
            flush(); clause_id, buf = c.group(1), []
        elif clause_id is not None:
            buf.append(line)
    flush()
    return clauses


def load_clauses(norms_dir: Path = NORMS_DIR) -> list[NormClause]:
    out: list[NormClause] = []
    for p in sorted(Path(norms_dir).glob("UN-*.md")):
        out.extend(parse_norm_markdown(p.read_text(encoding="utf-8")))
    return out
