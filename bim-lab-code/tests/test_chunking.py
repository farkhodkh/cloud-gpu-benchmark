"""Тесты bimai.chunking: покрытие пунктов, размеры окон, перекрытие, parent-child, совместимость."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.chunking import (build_doc_texts, chunk_by_clause, chunk_fixed, chunk_parent_child,  # noqa: E402
                            chunk_recursive, chunk_semantic, split_sentences, word_spans)
from bimai.corpus import load_clauses  # noqa: E402


@pytest.fixture(scope="module")
def clauses():
    return load_clauses()


def test_chunk_by_clause_backward_compatible(clauses):
    ch = chunk_by_clause(clauses)
    assert len(ch) == len(clauses)
    assert ch[0].chunk_id == f"{clauses[0].doc_id}:{clauses[0].clause_id}" and ch[0].clause_ids == [clauses[0].clause_id]
    assert ch[0].text.startswith(f"{clauses[0].doc_id} «") and "раздел" in ch[0].text
    assert chunk_by_clause(clauses, with_header=False)[0].text == clauses[0].text


def test_doc_text_spans(clauses):
    docs = build_doc_texts(clauses)
    assert len(docs) == 9
    d = docs[1]
    s, e, cid, _ = d.spans[5]
    assert d.text[s:e].startswith(cid + " ")
    assert d.clauses_in(s, e) == [cid]


def test_fixed_window_sizes_and_overlap(clauses):
    ch = chunk_fixed(clauses, size=50, overlap=10)
    assert all(len(word_spans(c.text)) <= 50 for c in ch)
    covered = {(c.doc_id, cid) for c in ch for cid in c.clause_ids}
    assert covered == {(c.doc_id, c.clause_id) for c in clauses}          # ни один пункт не потерян
    a, b = [c for c in ch if c.doc_id == "UN-02"][:2]
    assert a.meta["end"] > b.meta["start"]                               # окна перекрываются
    with pytest.raises(ValueError):
        chunk_fixed(clauses, size=10, overlap=10)


def test_contextual_header(clauses):
    ch = chunk_fixed(clauses, size=50, overlap=10, contextual=True)
    assert ch[0].text.startswith("UN-01 «") and ", раздел " in ch[0].text.split("\n")[0]


def test_recursive_respects_limit(clauses):
    ch = chunk_recursive(clauses, max_tokens=120)
    assert all(len(word_spans(c.text)) <= 120 for c in ch)
    assert {(c.doc_id, cid) for c in ch for cid in c.clause_ids} == {(c.doc_id, c.clause_id) for c in clauses}


def test_parent_child(clauses):
    children, parents = chunk_parent_child(clauses, child_tokens=30)
    assert len(children) > len(clauses) and len(parents) == len(clauses)
    assert all(ch.meta["parent_id"] in parents for ch in children)
    longest = max(clauses, key=lambda c: len(c.text))
    assert sum(ch.meta["parent_id"] == f"{longest.doc_id}:{longest.clause_id}" for ch in children) > 1


def test_split_sentences_keeps_table():
    s = split_sentences("Первое. Второе предложение.\n\nТаблица 1 — X\n\n| a | b |\n|---|---|\n| 1 | 2 |")
    assert s[0] == "Первое." and s[-1].startswith("| a | b |") and s[-1].endswith("| 1 | 2 |")


class _FakeEmb:
    dim = 2

    def encode(self, texts, kind):
        v = np.array([[1.0, 0.0] if "снег" in t.lower() else [0.0, 1.0] for t in texts], dtype=np.float32)
        return v


def test_semantic_splits_on_topic_change(clauses):
    ch = chunk_semantic([c for c in clauses if c.doc_id == "UN-02"], _FakeEmb(), threshold=0.5, max_sentences=50)
    assert len(ch) > 3
    assert {cid for c in ch for cid in c.clause_ids} == {c.clause_id for c in clauses if c.doc_id == "UN-02"}
