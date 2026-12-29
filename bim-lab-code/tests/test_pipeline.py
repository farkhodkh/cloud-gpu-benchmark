"""Тесты сквозного конвейера гл. 16 на эталоне e2e.jsonl: детерминированный путь (FakeLLM → fallback)."""
import json

import pytest

from bimai.agents import Decision, ScriptedApprover
from bimai.bim import RevitBackend
from bimai.evals.suite import check_e2e_case, load_e2e
from bimai.llm import FakeLLM
from bimai.pipeline import merge_answers, run
from bimai.services.resources import make_retriever


@pytest.fixture(scope="module")
def retriever():
    return make_retriever("bm25")


@pytest.fixture(scope="module")
def fake():
    # «модель», которая на всё отвечает мусором: конвейер обязан уйти в детерминированный fallback
    return FakeLLM(lambda messages, tools: "не знаю")


@pytest.mark.parametrize("case", load_e2e(), ids=lambda c: c["id"])
def test_e2e_golden(case, retriever, fake):
    res = run(case["text"], llm=fake, retriever=retriever)
    assert check_e2e_case(case, res) == []


def test_dialogue_then_artifacts(retriever, tmp_path):
    text = "Жилой дом в Казани, монолит"
    r1 = run(text, llm=None, retriever=retriever)
    assert r1.status == "needs_input" and len(r1.questions) == 3
    full = merge_answers(text, {"floors": "9 этажей", "dims": "36 на 14 м", "soil": "суглинок"})
    assert full.startswith("Жилой дом в Казани, монолит. 9 этажей")
    r2 = run(full, llm=None, retriever=retriever, out_dir=tmp_path)
    assert r2.status == "done" and r2.key_facts["levels"] == 9
    for key in ("design_package", "commands", "model", "plan_L1", "estimate", "explanatory_note", "trace"):
        assert key in r2.files
    note = (tmp_path / "explanatory_note.md").read_text(encoding="utf-8")
    assert "UN-02 п. 6.2" in note and "подписывает" in note
    trace = json.loads((tmp_path / "trace.json").read_text(encoding="utf-8"))
    assert [s["step"] for s in trace["trace"]] == ["parse", "spec", "agents", "bim", "artifacts", "total"]


def test_llm_usage_counted(retriever, fake):
    res = run("Жилой дом 9 этажей в Казани, 36×14 м, монолитный каркас, суглинок", llm=fake, retriever=retriever)
    assert res.llm_usage["by_stage"]["spec"]["calls"] > 0


def test_human_rejection_changes_design(retriever):
    approver = ScriptedApprover({"structural": [Decision(False, "хочу ленточный", {"foundation": "strip"})]})
    res = run("Трёхэтажный жилой дом из кирпича в Краснодаре, 24×12 м, грунт песок", llm=None, retriever=retriever,
              approve=approver)
    assert res.status == "done" and ("structural", False) in approver.seen


def test_revit_backend_dry_run(retriever, tmp_path):
    rb = RevitBackend(dry_run=True, echo=None)
    res = run("Трёхэтажный жилой дом из кирпича в Краснодаре, 24×12 м, грунт песок", llm=None, retriever=retriever,
              backend=rb, out_dir=tmp_path)
    assert res.status == "done" and "revit_calls" in res.files
    assert any("Wall.Create" in line for line in rb.calls)
