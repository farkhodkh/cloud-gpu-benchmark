"""Тесты RAG (гл. 06): токенизация, BM25, RRF, контекст, ссылки, grounding, пайплайн, build_spec."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.chunking import chunk_by_clause  # noqa: E402
from bimai.corpus import load_clauses  # noqa: E402
from bimai.llm import FakeLLM  # noqa: E402
from bimai.rag import (REFUSAL, Bm25Retriever, HybridRetriever, RagPipeline, SpecTrace, build_context,  # noqa: E402
                       build_spec, check_grounding, extract_citations, numbers_in, retrieval_metrics, rrf_fuse,
                       tokenize_ru)
from bimai.schemas import Chunk, Hit, ProjectRequest, Site  # noqa: E402


@pytest.fixture(scope="module")
def chunks():
    return chunk_by_clause(load_clauses())


@pytest.fixture(scope="module")
def bm25(chunks):
    return Bm25Retriever(chunks)


def _req(**kw):
    d = dict(raw_text="Жилой дом 9 этажей в Казани, 36×14 м, монолитный каркас, суглинок", building_type="residential",
             floors=9, length_m=36, width_m=14, structural_system="monolithic_frame",
             site=Site(city="Казань", soil="loam"))
    d.update(kw)
    return ProjectRequest(**d)


def test_tokenize_modes():
    assert tokenize_ru("Нагрузки 2,5 кПа в IV районе", "none") == ["нагрузки", "2.5", "кпа", "iv", "районе"]
    assert tokenize_ru("нагрузки нагрузкой", "stem")[0] == tokenize_ru("нагрузкой", "stem")[0]
    assert tokenize_ru("нагрузки перекрытий", "lemma") == ["нагрузка", "перекрытие"]


def test_bm25_finds_snow_and_filters(bm25):
    hits = bm25.retrieve("вес снегового покрова для IV снегового района", 3)
    assert hits[0].chunk.chunk_id == "UN-02:6.2" and hits[0].source == "bm25"
    assert all(h.chunk.doc_id == "UN-04" for h in bm25.retrieve("снег", 3, where={"doc_id": "UN-04"}))


def _hit(cid, s=1.0):
    return Hit(chunk=Chunk(chunk_id=cid, doc_id=cid.split(":")[0], clause_ids=[cid.split(":")[1]], text=cid), score=s)


def test_rrf_fuse():
    a = [_hit("UN-01:1"), _hit("UN-01:2")]
    b = [_hit("UN-01:2"), _hit("UN-01:3")]
    fused = rrf_fuse([a, b], k_rrf=60)
    assert [h.chunk.chunk_id for h in fused] == ["UN-01:2", "UN-01:1", "UN-01:3"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)


def test_hybrid_and_metrics(chunks, bm25):
    hyb = HybridRetriever([bm25, Bm25Retriever(chunks, mode="lemma")])
    ids = [h.chunk.chunk_id for h in hyb.retrieve("коэффициент надёжности для ветровой нагрузки", 5)]
    assert "UN-02:7.3" in ids
    m = retrieval_metrics([["a", "b"], ["c", "d"]], [{"b"}, {"x"}], ks=(1, 2))
    assert m == {"recall@1": 0.0, "hit@1": 0.0, "recall@2": 0.5, "hit@2": 0.5, "mrr": 0.25}


def test_context_budget_and_citations(bm25):
    hits = bm25.retrieve("снеговая нагрузка", 10)
    blocks = build_context(hits, budget_tokens=200)
    assert blocks and sum(len(b.text) // 3 + 12 for b in blocks) <= 200
    assert blocks[0].tag.startswith("[UN-")
    cits = extract_citations("Sg = 2.0 кПа [UN-02 п. 6.2], γf = 1.4 [UN-02, п. 6.4] и снова [UN-02 п. 6.2]")
    assert [(c.doc_id, c.clause_id) for c in cits] == [("UN-02", "6.2"), ("UN-02", "6.4")]


def test_grounding(bm25):
    blocks = build_context(bm25.retrieve("вес снегового покрова Sg по снеговым районам", 3))
    assert check_grounding("Для IV района Sg = 2.0 кПа [UN-02 п. 6.2].", blocks).ok
    bad = check_grounding("Для IV района Sg = 2.4 кПа [UN-02 п. 6.2].", blocks)
    assert not bad.ok and bad.unsupported_numbers == [2.4]
    assert "без опоры" in bad.reason
    assert not check_grounding("Sg = 2.0 кПа.", blocks).ok                     # число без ссылки
    assert not check_grounding("Sg = 2.0 кПа [UN-04 п. 3.2].", blocks).ok      # ссылка вне контекста
    assert numbers_in("п. 6.2 табл. 5.1 [UN-02 п. 6.2] UN-03 значение 1,4") == {1.4}


def test_pipeline_regenerates_on_hallucination(bm25):
    llm = FakeLLM(["Sg = 2.7 кПа [UN-02 п. 6.2].", "Для IV района Sg = 2.0 кПа [UN-02 п. 6.2]."])
    ans = RagPipeline(bm25, llm, k=3).answer("Какой вес снегового покрова для IV района?")
    assert ans.attempts == 2 and ans.grounding.ok and ans.citations[0].clause_id == "6.2"
    assert "<document" in llm.calls[0][-1]["content"]                          # шаблон norms_qa 1.1.0
    ref = RagPipeline(bm25, FakeLLM([REFUSAL]), k=3).answer("Сколько стоит кофе?")
    assert ref.text == REFUSAL and ref.grounding.ok


def test_build_spec_fallback(bm25):
    tr = SpecTrace()
    spec = build_spec(_req(), None, bm25, mode="fallback", trace=tr)
    vals = {(r.topic, r.value) for r in spec.requirements}
    for expected in [("снеговая нагрузка", 2.0), ("ветровая нагрузка", 0.3), ("полезная нагрузка", 1.5),
                     ("высота этажа", 2.8), ("лифты", 1.0), ("глубина заложения", 1.6), ("основание", 220.0),
                     ("толщина плиты", 0.16), ("сечение колонн", 0.4), ("тепловая защита", 3.35)]:
        assert expected in vals, expected
    assert all(r.citations for r in spec.requirements)
    assert spec.request.site.snow_district == "IV" and spec.request.site.frost_depth_m == 1.6
    assert {s.code for s in spec.sections} == {"ПЗ", "ПЗУ", "АР", "КР", "ИОС", "ПОС", "ПБ", "ОДИ", "ЭЭ", "СМ"}
    assert any("2.8" in a for a in spec.assumptions)


def test_build_spec_rejects_unsupported_llm_values(bm25):
    bad = '{"requirements": [{"topic": "снеговая нагрузка", "statement": "Sg = 9.9 кПа", "value": 9.9, ' \
          '"unit": "кПа", "citations": [{"doc_id": "UN-02", "clause_id": "6.2"}]}]}'
    good = '{"requirements": [{"topic": "x", "statement": "R0 = 220 кПа", "value": 220, "unit": "кПа", ' \
           '"citations": [{"doc_id": "UN-03", "clause_id": "5.1"}]}]}'
    llm = FakeLLM(lambda msgs, tools: good if "основание" in msgs[-1]["content"] else bad)
    tr = SpecTrace()
    spec = build_spec(_req(), llm, bm25, mode="auto", trace=tr)
    rows = {r["topic"]: r for r in tr.rows}
    assert rows["снеговая нагрузка"]["accepted"] == 0 and rows["снеговая нагрузка"]["source"].startswith("fallback")
    assert rows["основание"]["source"] == "llm"
    assert any(r.value == 2.0 and r.topic == "снеговая нагрузка" for r in spec.requirements)
    assert not any(r.value == 9.9 for r in spec.requirements)


def test_validate_llm_requirements_checks_units():
    from bimai.rag import ContextBlock, Topic, validate_llm_requirements
    from bimai.schemas import Citation, Requirement
    blocks = [ContextBlock("[UN-03 п. 5.1]", "UN-03", "5.1", "5", "R0 = 220 кПа при b = 1 м, d = 2 м", 1.0)]
    topic = Topic("foundation", "глубина заложения", [], "UN-03", ("м",))
    bad = Requirement(topic="глубина заложения", statement="d ≥ 2.0 кПа", value=2.0, unit="кПа",
                      citations=[Citation(doc_id="UN-03", clause_id="5.1")])
    good = bad.model_copy(update={"unit": "м", "statement": "d = 2 м"})
    ok, why = validate_llm_requirements([bad, good], blocks, topic, set())
    assert [r.unit for r in ok] == ["м"] and "единица" in why[0]
