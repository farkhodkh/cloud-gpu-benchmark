"""Тесты агентов гл. 12: детерминированный путь, ScriptedLLM, оркестратор, human-in-the-loop, сбои."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.agents import (ArchitectAgent, Decision, EstimatorAgent, LoadsAgent, Orchestrator,  # noqa: E402
                          ScriptedApprover, ScriptedLLM, StageFailed, StructuralAgent, tool_call)
from bimai.agents.common import AgentInputError, BuildingParams  # noqa: E402
from bimai.agents.loop import Tool, choose_option, normalize_tool_call, run_tool_loop  # noqa: E402
from bimai.agents.orchestrator import PipelineState  # noqa: E402
from bimai.agents.sample import sample_spec  # noqa: E402
from bimai.interfaces import LLMClient, LLMResult  # noqa: E402
from bimai.schemas import Site, StructuralSystem  # noqa: E402
from pydantic import BaseModel  # noqa: E402


@pytest.fixture(scope="module")
def pipeline():
    return Orchestrator().run(sample_spec())


def test_params_from_city():
    p = BuildingParams.from_spec(sample_spec())
    assert (p.snow_district, p.wind_district, p.frost_depth_m, p.footing_depth_m) == ("IV", "II", 1.6, 1.6)


def test_missing_dims_raise():
    with pytest.raises(AgentInputError):
        BuildingParams.from_spec(sample_spec(length_m=None))


def test_architect_geometry(pipeline):
    a = pipeline.architecture
    assert a.grid.x_m == [0, 6, 12, 18, 24, 30, 36] and a.grid.y_m == [0, 6, 8, 14]
    assert len(a.levels) == 10 and a.levels[-1].elevation_m == 27.0
    l1 = [r for r in a.rooms if r.level == "L1" and r.name.startswith("Кв.")]
    assert len(l1) == 11 and all(r.area_m2 >= 28 for r in l1)
    assert len({w.id for w in a.walls}) == len(a.walls)


def test_structural_design(pipeline):
    s = pipeline.structure
    assert len(s.columns) == 9 * 28 and s.columns[0].section_m == (0.4, 0.4)
    assert {sl.thickness_m for sl in s.slabs} == {0.2}
    assert [f.kind for f in s.foundations] == ["slab"]       # отдельные подошвы пересекаются → плита
    assert s.materials["concrete_columns"] == "B30"          # крайняя колонна не проходит на B25


def test_loads_report(pipeline):
    r = pipeline.loads
    assert all(c.ok for c in r.foundation_checks)
    assert r.foundation_checks[0].utilization == pytest.approx(0.494, abs=1e-3)
    assert {i.kind for i in r.items} == {"dead", "live", "snow", "wind"}
    assert all(i.citation and i.citation.clause_id for i in r.items)


def test_estimate(pipeline):
    e = pipeline.estimate
    assert e.total_rub == e.direct_costs_rub + e.overhead_rub + e.profit_rub + e.vat_rub
    assert e.overhead_rub == round(e.direct_costs_rub * 0.12)
    codes = {ln.code for ln in e.lines}
    assert {"УР-02-003", "УР-03-001", "УР-03-002", "УР-07-001"} <= codes and "УР-02-004" not in codes


def test_brick_building_uses_strips():
    spec = sample_spec(floors=5, structural_system=StructuralSystem.brick_walls,
                       site=Site(city="Москва", soil="sandy_loam"))
    st = Orchestrator().run(spec)
    assert not st.structure.columns
    assert {f.kind for f in st.structure.foundations} == {"strip"}
    assert all(c.ok for c in st.loads.foundation_checks)


def test_low_rise_frame_uses_pads():
    st = Orchestrator().run(sample_spec(floors=3, width_m=12.0, site=Site(city="Сочи", soil="sand")))
    assert {f.kind for f in st.structure.foundations} == {"pad"}
    assert all(c.ok for c in st.loads.foundation_checks)


# ---------------------------------------------------------------- LLM-части

def test_scripted_llm_is_llmclient():
    assert isinstance(ScriptedLLM([]), LLMClient)


def test_normalize_openai_format():
    cid, name, args = normalize_tool_call({"id": "x", "function": {"name": "f", "arguments": '{"a": 1}'}})
    assert (cid, name, args) == ("x", "f", {"a": 1})


def test_choose_option_retries_and_defaults():
    llm = ScriptedLLM([tool_call("choose_option", option="studio"), tool_call("choose_option", option="1-2room")])
    ch = choose_option(llm, "?", {"1room": "", "1-2room": ""}, "1room")
    assert (ch.option, ch.source) == ("1-2room", "llm")
    bad = ScriptedLLM([tool_call("choose_option", option="x")], repeat_last=True)
    assert choose_option(bad, "?", {"a": "", "b": ""}, "a").source == "default"
    assert choose_option(None, "?", {"a": ""}, "a").option == "a"


def test_architect_with_llm_choice():
    llm = ScriptedLLM([tool_call("choose_option", option="1-2room", reason="семьи")])
    a = ArchitectAgent(llm=llm).run(sample_spec())
    names = {r.name.split("(")[1] for r in a.rooms if r.level == "L1" and r.name.startswith("Кв.")}
    assert names == {"1-комн.)", "2-комн.)"}


def test_tool_loop_feeds_errors_back():
    class A(BaseModel):
        n: int

    tool = Tool("double", "x2", A, lambda a: a.n * 2)
    llm = ScriptedLLM([tool_call("double", n="abc"), tool_call("nope"), tool_call("double", n=21), "готово"])
    res = run_tool_loop(llm, [{"role": "user", "content": "?"}], [tool])
    assert [s.ok for s in res.steps] == [False, False, True] and res.steps[-1].result == "42"
    assert res.final_text == "готово"


def test_supervisor_with_rejection():
    llm = ScriptedLLM([tool_call("run_architect", apartment_mix="1room"),
                       tool_call("run_architect", apartment_mix="1-2room"),
                       tool_call("run_structural"), tool_call("run_loads"), tool_call("run_estimate"), "ok"])
    human = ScriptedApprover({"architect": [Decision(False, "нужны 2-комн.", {"apartment_mix": "1-2room"})]})
    st, res = Orchestrator(approve=human).run_with_llm(sample_spec(), llm)
    assert st.estimate is not None and res.final_text == "ok"
    assert human.seen[0] == ("architect", False)
    assert any(e.status == "rejected" for e in st.trace)


def test_supervisor_nudges_when_model_stops_early():
    llm = ScriptedLLM([tool_call("run_architect"), "всё готово!",
                       tool_call("run_structural"), tool_call("run_loads"), tool_call("run_estimate"), "теперь всё"])
    st, res = Orchestrator().run_with_llm(sample_spec(), llm)
    assert st.estimate is not None
    assert [e.stage for e in st.trace].count("supervisor") == 1


def test_pipeline_reject_then_rerun_invalidates_downstream():
    human = ScriptedApprover({"structural": [Decision(False, "хочу посмотреть ещё раз")]})
    st = Orchestrator(approve=human).run(sample_spec())
    assert [e.status for e in st.trace if e.stage == "structural"] == ["ok", "rejected", "ok", "approved"]
    o = Orchestrator()
    s2 = PipelineState(sample_spec())
    for stage in ("architect", "structural", "loads"):
        o.run_stage(s2, stage)
    o.run_stage(s2, "architect", {"apartment_mix": "1-2room"})
    assert s2.structure is None and s2.loads is None


def test_invalid_output_is_caught():
    class Broken(StructuralAgent):
        def run(self, spec, arch, *, overrides=None):
            d = super().run(spec, arch).model_dump()
            d["slabs"][0]["thickness_m"] = "толстая"
            return d

    o = Orchestrator(structural=Broken(), max_attempts=2)
    with pytest.raises(StageFailed):
        o.run(sample_spec())


def test_prerequisites_enforced():
    o = Orchestrator()
    with pytest.raises(StageFailed):
        o.run_stage(PipelineState(sample_spec()), "loads")


def test_agents_standalone_types():
    spec = sample_spec()
    a = ArchitectAgent().run(spec)
    s = StructuralAgent().run(spec, a)
    assert LoadsAgent().run(spec, a, s).foundation_checks
    assert EstimatorAgent().run(spec, a, s).lines
    assert isinstance(LLMResult(text="x"), LLMResult)
