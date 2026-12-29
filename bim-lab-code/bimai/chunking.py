"""Чанкинг (гл. 04): как нарезать нормы на фрагменты для поиска.

Стратегии:
    chunk_by_clause      один пункт = один фрагмент + контекстный заголовок (базовая стратегия NormaBIM);
    chunk_fixed          окна фиксированной длины в токенах с перекрытием (не знает о структуре);
    chunk_recursive      рекурсивное деление по разделителям: абзац → строка → предложение → слово;
    chunk_parent_child   ищем по мелким «детям» (предложения), отдаём LLM «родителя» (весь пункт);
    chunk_semantic       режем там, где падает сходство соседних предложений (нужен эмбеддер).

Каждый фрагмент знает, какие пункты он покрывает (Chunk.clause_ids) — по ним считаются метрики и ссылки.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .schemas import Chunk, NormClause


def clause_header(c: NormClause) -> str:
    return f"{c.doc_id} «{c.doc_title}», раздел {c.section}, п. {c.clause_id}"


def chunk_by_clause(clauses: list[NormClause], with_header: bool = True) -> list[Chunk]:
    out = []
    for c in clauses:
        text = f"{clause_header(c)}\n{c.text}" if with_header else c.text
        out.append(Chunk(
            chunk_id=f"{c.doc_id}:{c.clause_id}", doc_id=c.doc_id, clause_ids=[c.clause_id],
            text=text, meta={"section": c.section, "based_on": c.based_on},
        ))
    return out


# ---------------------------------------------------------------- документ как сплошной текст


@dataclass
class DocText:
    """Документ, склеенный в один текст (как после извлечения из PDF), и границы пунктов в нём."""

    doc_id: str
    doc_title: str
    text: str
    spans: list[tuple[int, int, str, str]]        # (начало, конец, clause_id, section)

    def clauses_in(self, start: int, end: int) -> list[str]:
        return [cid for s, e, cid, _ in self.spans if s < end and e > start]

    def section_at(self, pos: int) -> str:
        for s, e, _, sec in self.spans:
            if pos < e:
                return sec
        return self.spans[-1][3] if self.spans else ""


def build_doc_texts(clauses: list[NormClause]) -> list[DocText]:
    """Пункты → документы: заголовок раздела отдельной строкой, затем «5.2 текст пункта», между блоками — пустая строка."""
    docs: dict[str, DocText] = {}
    last_section: dict[str, str] = {}
    for c in clauses:
        d = docs.setdefault(c.doc_id, DocText(c.doc_id, c.doc_title, "", []))
        if last_section.get(c.doc_id) != c.section:
            d.text += ("\n\n" if d.text else "") + c.section
            last_section[c.doc_id] = c.section
        d.text += "\n\n"
        start = len(d.text)
        d.text += f"{c.clause_id} {c.text}"
        d.spans.append((start, len(d.text), c.clause_id, c.section))
    return list(docs.values())


TokenSpans = Callable[[str], list[tuple[int, int]]]


def word_spans(text: str) -> list[tuple[int, int]]:
    """Запасной «токенизатор»: слова и знаки (без внешних зависимостей)."""
    return [m.span() for m in re.finditer(r"\w+|[^\w\s]", text)]


def hf_token_spans(tokenizer) -> TokenSpans:
    """Границы токенов настоящего токенизатора HF (нужен fast-токенизатор с offset mapping)."""
    def f(text: str) -> list[tuple[int, int]]:
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return [(s, e) for s, e in enc["offset_mapping"] if e > s]
    return f


def _make_chunk(doc: DocText, start: int, end: int, n: int, strategy: str, contextual: bool,
                extra_meta: dict | None = None) -> Chunk | None:
    body = doc.text[start:end].strip()
    cids = doc.clauses_in(start, end)
    if not body or not cids:
        return None
    text = f"{doc.doc_id} «{doc.doc_title}», раздел {doc.section_at(start)}\n{body}" if contextual else body
    return Chunk(chunk_id=f"{doc.doc_id}:{strategy}:{n}", doc_id=doc.doc_id, clause_ids=cids, text=text,
                 meta={"strategy": strategy, "start": start, "end": end, **(extra_meta or {})})


def chunk_fixed(clauses: list[NormClause], size: int = 128, overlap: int = 32,
                token_spans: TokenSpans = word_spans, contextual: bool = False) -> list[Chunk]:
    """Окна по `size` токенов с шагом size − overlap внутри каждого документа.
    Перекрытие нужно, чтобы фраза на границе окна целиком попала хотя бы в один фрагмент."""
    if not 0 <= overlap < size:
        raise ValueError("нужно 0 ≤ overlap < size")
    out: list[Chunk] = []
    for doc in build_doc_texts(clauses):
        spans = token_spans(doc.text)
        step, n = size - overlap, 0
        for i in range(0, max(1, len(spans)), step):
            win = spans[i:i + size]
            if not win:
                break
            ch = _make_chunk(doc, win[0][0], win[-1][1], n, "fixed", contextual)
            if ch:
                out.append(ch)
                n += 1
            if i + size >= len(spans):
                break
    return out


SEPARATORS = ["\n\n", "\n", ". ", "; ", ", ", " "]


def _recursive_split(text: str, start: int, max_tokens: int, count: Callable[[str], int],
                     seps: list[str]) -> list[tuple[int, int]]:
    """Делим [start, start+len(text)) на куски ≤ max_tokens: сначала по самому «крупному» разделителю,
    мелкие соседние куски снова склеиваем, слишком большие делим следующим разделителем."""
    if count(text) <= max_tokens or not seps:
        return [(start, start + len(text))]
    sep, rest = seps[0], seps[1:]
    pieces, pos = [], 0
    for part in text.split(sep):
        pieces.append((pos, pos + len(part) + len(sep)))
        pos += len(part) + len(sep)
    pieces[-1] = (pieces[-1][0], len(text))
    out: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = None
    for s, e in pieces:
        if count(text[s:e]) > max_tokens:
            if cur:
                out.append(cur)
                cur = None
            out += _recursive_split(text[s:e], start + s, max_tokens, count, rest)
            continue
        if cur and count(text[cur[0] - start:e]) <= max_tokens:
            cur = (cur[0], start + e)
        else:
            if cur:
                out.append(cur)
            cur = (start + s, start + e)
    if cur:
        out.append(cur)
    return out


def chunk_recursive(clauses: list[NormClause], max_tokens: int = 200, token_spans: TokenSpans = word_spans,
                    contextual: bool = False, separators: list[str] | None = None) -> list[Chunk]:
    """Рекурсивный сплиттер (как RecursiveCharacterTextSplitter в LangChain, но по токенам).
    Не знает про номера пунктов, но старается резать по абзацам — у норм абзац почти всегда = пункт."""
    count = lambda s: len(token_spans(s))  # noqa: E731
    out: list[Chunk] = []
    for doc in build_doc_texts(clauses):
        for n, (s, e) in enumerate(_recursive_split(doc.text, 0, max_tokens, count, separators or SEPARATORS)):
            ch = _make_chunk(doc, s, e, n, "recursive", contextual)
            if ch:
                out.append(ch)
    return out


_SENT = re.compile(r"(?<=[.;:])\s+(?=[А-ЯЁA-Z|])|\n\n")


def split_sentences(text: str) -> list[str]:
    """Простое деление на предложения; таблица markdown остаётся одним куском."""
    parts = [p.strip() for p in _SENT.split(text) if p and p.strip()]
    out: list[str] = []
    for p in parts:
        if out and out[-1].startswith("|") and p.startswith("|"):
            out[-1] += "\n" + p
        else:
            out.append(p)
    return out


def chunk_parent_child(clauses: list[NormClause], child_tokens: int = 48,
                       token_spans: TokenSpans = word_spans) -> tuple[list[Chunk], dict[str, Chunk]]:
    """Small-to-big: «дети» — группы предложений пункта до child_tokens токенов, с контекстным заголовком;
    «родитель» — весь пункт (chunk_by_clause). Ищем по детям, в LLM отдаём родителя (meta['parent_id'])."""
    parents = {p.chunk_id: p for p in chunk_by_clause(clauses)}
    children: list[Chunk] = []
    for c in clauses:
        pid = f"{c.doc_id}:{c.clause_id}"
        groups, cur = [], ""
        for s in split_sentences(c.text):
            cand = f"{cur} {s}".strip()
            if cur and len(token_spans(cand)) > child_tokens:
                groups.append(cur)
                cur = s
            else:
                cur = cand
        if cur:
            groups.append(cur)
        for i, g in enumerate(groups):
            children.append(Chunk(
                chunk_id=f"{pid}#{i}", doc_id=c.doc_id, clause_ids=[c.clause_id],
                text=f"{c.doc_id}, {c.section}, п. {c.clause_id}: {g}",
                meta={"strategy": "child", "parent_id": pid},
            ))
    return children, parents


def chunk_semantic(clauses: list[NormClause], embedder, threshold: float = 0.80, max_sentences: int = 12,
                   contextual: bool = True) -> list[Chunk]:
    """Семантический чанкинг: предложения документа подряд; новый фрагмент начинается, когда косинус
    соседних предложений < threshold (сменилась тема) или набралось max_sentences предложений."""
    out: list[Chunk] = []
    for doc in build_doc_texts(clauses):
        sents: list[tuple[int, int]] = []
        for s, e, _, _ in doc.spans:                          # предложения внутри пунктов, с позициями
            pos = s
            for sent in split_sentences(doc.text[s:e]):
                i = doc.text.index(sent[:20], pos)
                sents.append((i, i + len(sent)))
                pos = i + len(sent)
        vecs = embedder.encode([doc.text[s:e] for s, e in sents], "passage")
        sims = np.sum(vecs[1:] * vecs[:-1], axis=1)
        start, n, k = 0, 0, 0
        for i in range(1, len(sents) + 1):
            k += 1
            if i == len(sents) or sims[i - 1] < threshold or k >= max_sentences:
                ch = _make_chunk(doc, sents[start][0], sents[i - 1][1], n, "semantic", contextual)
                if ch:
                    out.append(ch)
                    n += 1
                start, k = i, 0
    return out
