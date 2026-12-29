"""Проверка списка BIMCommand до отправки в BIM-движок (гл. 13).

Ошибку дешевле поймать здесь, чем откатывать транзакцию в Revit. Проверки:
- схема параметров каждой операции (pydantic-модели из commands.PARAM_MODELS);
- уникальность id, существование зависимостей, отсутствие циклов;
- наружные стены каждого уровня образуют замкнутый контур;
- проём помещается в стене (по длине и по высоте) и не пересекается с соседним;
- помещения и колонны лежат внутри контура здания.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Literal

from pydantic import ValidationError

from bimai.schemas import BIMCommand

from .commands import PARAM_MODELS, CycleError, topo_sort, wall_length

TOL = 1e-3


@dataclass
class Issue:
    severity: Literal["error", "warning"]
    code: str
    command_id: str
    message: str

    def __str__(self) -> str:
        return f"[{self.severity}] {self.code} {self.command_id}: {self.message}"


def _key(p: dict) -> tuple[float, float]:
    return round(p["x"], 3), round(p["y"], 3)


def point_in_polygon(x: float, y: float, poly: list[tuple[float, float]], tol: float = TOL) -> bool:
    """Луч вправо + «на границе считается внутри»."""
    n = len(poly)
    for i in range(n):
        (ax, ay), (bx, by) = poly[i], poly[(i + 1) % n]
        cross = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
        if abs(cross) <= tol * max(1.0, abs(bx - ax) + abs(by - ay)) and \
                min(ax, bx) - tol <= x <= max(ax, bx) + tol and min(ay, by) - tol <= y <= max(ay, by) + tol:
            return True
    inside = False
    for i in range(n):
        (ax, ay), (bx, by) = poly[i], poly[(i + 1) % n]
        if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
            inside = not inside
    return inside


def exterior_loop(walls: list[dict]) -> tuple[list[tuple[float, float]] | None, str]:
    """Собирает контур из отрезков наружных стен. → (вершины по порядку, '') или (None, причина)."""
    if len(walls) < 3:
        return None, f"наружных стен {len(walls)} < 3"
    adj: dict[tuple, list[tuple]] = defaultdict(list)
    for w in walls:
        a, b = _key(w["start"]), _key(w["end"])
        adj[a].append(b)
        adj[b].append(a)
    bad = [v for v, nb in adj.items() if len(nb) != 2]
    if bad:
        return None, f"в узлах {bad[:3]} сходится не по 2 стены — контур разомкнут"
    start = next(iter(adj))
    loop, prev, cur = [start], None, start
    while True:
        nxt = adj[cur][0] if adj[cur][0] != prev else adj[cur][1]
        if nxt == start:
            break
        loop.append(nxt)
        prev, cur = cur, nxt
        if len(loop) > len(adj):
            break
    if len(loop) != len(adj):
        return None, "стены образуют несколько отдельных контуров"
    return loop, ""


def check_commands(cmds: list[BIMCommand]) -> list[Issue]:
    issues: list[Issue] = []
    # 1. схема параметров
    for c in cmds:
        try:
            PARAM_MODELS[c.op].model_validate(c.params)
        except ValidationError as e:
            err = e.errors(include_url=False)[0]
            issues.append(Issue("error", "params", c.id, f"{'.'.join(map(str, err['loc']))}: {err['msg']}"))
    # 2. id и зависимости
    counts = Counter(c.id for c in cmds)
    for cid, n in counts.items():
        if n > 1:
            issues.append(Issue("error", "duplicate_id", cid, f"id встречается {n} раза"))
    ids = set(counts)
    for c in cmds:
        for d in c.depends_on:
            if d not in ids:
                issues.append(Issue("error", "missing_dep", c.id, f"зависимость {d} не найдена"))
    if not any(i.code == "duplicate_id" for i in issues):
        try:
            topo_sort(cmds)
        except CycleError as e:
            issues.append(Issue("error", "cycle", "*", str(e)))
    if any(i.code == "params" for i in issues):
        return issues          # геометрию с битыми параметрами не проверяем
    # 3. геометрия
    walls = {c.id: c for c in cmds if c.op == "create_wall"}
    loops: dict[str, list[tuple[float, float]]] = {}
    for level in sorted({w.params["level"] for w in walls.values()}):
        ext = [w.params for w in walls.values() if w.params["level"] == level and w.params["kind"] == "exterior"]
        loop, why = exterior_loop(ext)
        if loop is None:
            issues.append(Issue("error", "open_loop", f"level:{level}", why))
        else:
            loops[level] = loop
    by_wall: dict[str, list[BIMCommand]] = defaultdict(list)
    for c in cmds:
        if c.op != "create_opening":
            continue
        p = c.params
        host = walls.get(p["wall"])
        if host is None:
            issues.append(Issue("error", "opening_host", c.id, f"стена-основа {p['wall']} не найдена"))
            continue
        length, h = wall_length(host.params), host.params["height_m"]
        if p["offset_m"] < -TOL or p["offset_m"] + p["width_m"] > length + TOL:
            issues.append(Issue("error", "opening_fit", c.id,
                                f"проём [{p['offset_m']:g}; {p['offset_m'] + p['width_m']:g}] м за пределами стены длиной {length:g} м"))
        if p["sill_m"] + p["height_m"] > h + TOL:
            issues.append(Issue("error", "opening_fit", c.id,
                                f"верх проёма {p['sill_m'] + p['height_m']:g} м выше стены {h:g} м"))
        by_wall[p["wall"]].append(c)
    for wid, ops in by_wall.items():
        ops = sorted(ops, key=lambda c: c.params["offset_m"])
        for a, b in zip(ops, ops[1:]):
            if a.params["offset_m"] + a.params["width_m"] > b.params["offset_m"] + TOL:
                issues.append(Issue("error", "opening_overlap", b.id, f"пересекается с {a.id} в стене {wid}"))
    for c in cmds:
        if c.op == "create_room":
            loop = loops.get(c.params["level"])
            if loop and not all(point_in_polygon(p["x"], p["y"], loop) for p in c.params["polygon"]):
                issues.append(Issue("error", "room_outside", c.id, "помещение выходит за контур наружных стен"))
        elif c.op == "create_column":
            loop = loops.get(c.params["level"])
            if loop and not point_in_polygon(c.params["x"], c.params["y"], loop):
                issues.append(Issue("error", "column_outside", c.id, "колонна вне контура здания"))
    return issues


def errors(issues: list[Issue]) -> list[Issue]:
    return [i for i in issues if i.severity == "error"]
