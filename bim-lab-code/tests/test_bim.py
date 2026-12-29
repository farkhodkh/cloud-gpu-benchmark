"""Тесты обобщённого BIM-интерфейса гл. 13: команды, сортировка, проверки, MockBackend, SVG, Revit dry-run."""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.agents import Orchestrator  # noqa: E402
from bimai.agents.sample import sample_spec  # noqa: E402
from bimai.bim.commands import CycleError, design_to_commands, topo_sort  # noqa: E402
from bimai.bim.mock import MockBackend, apply_all  # noqa: E402
from bimai.bim.revit_stub import FT, RevitBackend, to_wire  # noqa: E402
from bimai.bim.svg import plan_svg  # noqa: E402
from bimai.bim.validate import check_commands, exterior_loop, point_in_polygon  # noqa: E402
from bimai.interfaces import BIMBackend  # noqa: E402
from bimai.schemas import BIMCommand  # noqa: E402


@pytest.fixture(scope="module")
def cmds():
    st = Orchestrator().run(sample_spec())
    return design_to_commands(st.architecture, st.structure, st.loads)


def test_commands_ordered_and_valid(cmds):
    assert check_commands(cmds) == []
    pos = {c.id: i for i, c in enumerate(cmds)}
    assert all(pos[d] < pos[c.id] for c in cmds for d in c.depends_on)
    assert cmds[0].op == "create_level" and cmds[-1].op == "set_parameter"


def test_topo_sort_cycle_and_duplicates():
    a = BIMCommand(id="a", op="create_level", params={}, depends_on=["b"])
    b = BIMCommand(id="b", op="create_level", params={}, depends_on=["a"])
    with pytest.raises(CycleError):
        topo_sort([a, b])
    with pytest.raises(ValueError):
        topo_sort([a, a])


def test_validator_catches_errors(cmds):
    broken = [c.model_copy(deep=True) for c in cmds]
    by = {c.id: c for c in broken}
    by["opening:WIN-L1-S-1"].params["offset_m"] = 35.0
    by["opening:WIN-L1-N-1"].params["sill_m"] = 2.0                       # 2.0 + 1.5 > 3.0
    by["room:R-L1-A1"].params["polygon"][0] = {"x": -1, "y": -1}
    broken = [c for c in broken if c.id != "wall:W-L2-N"] + [broken[0]]
    codes = {i.code for i in check_commands(broken)}
    assert {"opening_fit", "room_outside", "open_loop", "missing_dep", "duplicate_id"} <= codes


def test_param_schema_error_reported(cmds):
    c = cmds[0].model_copy(deep=True)
    c.params = {"name": "L1"}
    assert [i.code for i in check_commands([c])] == ["params"]


def test_overlapping_openings(cmds):
    broken = [c.model_copy(deep=True) for c in cmds]
    by = {c.id: c for c in broken}
    by["opening:WIN-L1-S-2"].params["offset_m"] = by["opening:WIN-L1-S-1"].params["offset_m"] + 0.5
    assert "opening_overlap" in {i.code for i in check_commands(broken)}


def test_geometry_helpers():
    sq = [(0, 0), (10, 0), (10, 5), (0, 5)]
    assert point_in_polygon(5, 2, sq) and point_in_polygon(10, 2, sq) and not point_in_polygon(11, 2, sq)
    walls = [{"start": {"x": a[0], "y": a[1]}, "end": {"x": b[0], "y": b[1]}} for a, b in zip(sq, sq[1:] + sq[:1])]
    loop, _ = exterior_loop(walls)
    assert loop is not None and len(loop) == 4
    assert exterior_loop(walls[:3])[0] is None


def test_mock_idempotent_and_update(cmds):
    m = MockBackend()
    assert isinstance(m, BIMBackend)
    s1 = apply_all(m, cmds, "p")
    s2 = apply_all(m, cmds, "p")
    assert s1["created"] == len(cmds) and s2["unchanged"] == len(cmds) and s2["created"] == 0
    changed = [c.model_copy(deep=True) for c in cmds]
    next(c for c in changed if c.id == "wall:W-L1-S").params["thickness_m"] = 0.3
    s3 = apply_all(m, changed, "p")
    assert s3["updated"] == 1 and m.elements["wall:W-L1-S"]["version"] == 2


def test_mock_missing_dep_and_rollback(cmds):
    m = MockBackend()
    m.begin("p")
    r = m.apply(cmds[-1])            # set_parameter без элемента
    assert not r.ok
    m.apply(cmds[0])
    m.rollback()
    assert m.elements == {}
    with pytest.raises(RuntimeError):
        m.apply(cmds[0])


def test_svg_well_formed(cmds):
    svg = plan_svg(cmds, "L1")
    root = ET.fromstring(svg)
    ns = "{http://www.w3.org/2000/svg}"
    texts = [t.text for t in root.iter(f"{ns}text")]
    for label in ["1", "7", "А", "Г", "Коридор"]:
        assert label in texts
    assert len(list(root.iter(f"{ns}rect"))) >= 28 + 1           # колонны + фон
    with pytest.raises(ValueError):
        plan_svg(cmds, "нет-такого")


def test_revit_dry_run_feet(cmds):
    rb = RevitBackend(echo=None)
    stats = apply_all(rb, cmds, "p")
    assert stats["planned_calls"] == len(cmds)
    wall = next(line for line in rb.calls if line.startswith("Wall.Create"))
    assert f"{36 / FT:.3f}" in wall and f"{3 / FT:.3f}" in wall
    with pytest.raises(NotImplementedError):
        RevitBackend(dry_run=False).begin("p")


def test_to_wire_converts_lengths(cmds):
    w = to_wire(next(c for c in cmds if c.id == "wall:W-L1-S"))
    assert w["units"] == "ft" and w["params"]["thickness_ft"] == pytest.approx(0.25 / FT, rel=1e-6)
    assert w["params"]["end"]["x"] == pytest.approx(36 / FT, rel=1e-6) and w["params"]["kind"] == "exterior"
    r = to_wire(next(c for c in cmds if c.op == "create_room"))
    assert "area_ft2" in r["params"]
