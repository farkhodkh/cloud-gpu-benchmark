"""RevitBackend — заготовка адаптера Revit для шага 2 (гл. 13). В этом курсе Revit не подключается.

Что уже работает:
- режим dry_run=True: переводит метры в футы (внутренние единицы Revit) и печатает, какие вызовы
  Revit API выполнит адаптер для каждой BIMCommand. Revit для этого не нужен;
- to_wire(): та же команда в формате JSON для моста «Python → Revit add-in» (контракт CONTRACT ниже).

Что будет на шаге 2 (dry_run=False сейчас бросает NotImplementedError):
- C#-надстройка (add-in) внутри Revit принимает пакеты команд по HTTP/именованному каналу и выполняет их
  в ExternalEvent (вызывать Revit API можно только из потока Revit, внутри Transaction);
- либо pyRevit-скрипт читает commands.json и выполняет те же вызовы;
- либо облако: Autodesk Platform Services, Revit Automation API (бывш. Design Automation for Revit):
  AppBundle с тем же кодом, Activity и WorkItem, без настольного Revit.
"""
from __future__ import annotations

import math
from typing import Any, Callable

from bimai.interfaces import BIMResult
from bimai.schemas import BIMCommand

FT = 0.3048          # 1 фут = 0.3048 м точно; внутренние единицы длины Revit — футы
FT2 = FT * FT

# поля params, которые являются длинами (м → фут) и площадями (м² → фут²)
LENGTH_KEYS = {"elevation_m", "height_m", "thickness_m", "offset_m", "width_m", "sill_m", "depth_m", "x", "y"}
AREA_KEYS = {"area_m2"}


def m2ft(v: float) -> float:
    """В самом Revit то же делает UnitUtils.ConvertToInternalUnits(v, UnitTypeId.Meters)."""
    return v / FT


def to_wire(cmd: BIMCommand) -> dict[str, Any]:
    """BIMCommand → JSON для моста: все длины в футах, ключи *_m → *_ft."""
    def conv(obj: Any, key: str = "") -> Any:
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                nk = k[:-2] + "_ft" if k.endswith("_m") else k[:-3] + "_ft2" if k.endswith("_m2") else k
                out[nk] = conv(v, k)
            return out
        if isinstance(obj, list):
            return [conv(v, key) for v in obj]
        if isinstance(obj, (int, float)) and not isinstance(obj, bool):
            if key in LENGTH_KEYS or key == "section_m":
                return round(obj / FT, 6)
            if key in AREA_KEYS:
                return round(obj / FT2, 4)
        return obj
    return {"id": cmd.id, "op": cmd.op, "depends_on": cmd.depends_on, "params": conv(cmd.params), "units": "ft"}


# Контракт JSON-over-HTTP между Python (NormaBIM) и надстройкой Revit. Надстройка слушает localhost.
CONTRACT: dict[str, Any] = {
    "base_url": "http://127.0.0.1:48884/normabim/v1",
    "endpoints": {
        "POST /sessions": {"request": {"project": "str", "document": "путь к .rvt или 'active'"},
                           "response": {"session_id": "str", "revit_version": "2027", "units": "ft"}},
        "POST /sessions/{id}/commands": {"request": {"commands": "list[to_wire(BIMCommand)] — пакет до 500 команд",
                                                     "dry_run": "bool"},
                                         "response": {"results": "list[{command_id, ok, element_id, message}]"}},
        "POST /sessions/{id}/commit": {"response": {"created": "int", "updated": "int", "unchanged": "int",
                                                    "failed": "int"}},
        "POST /sessions/{id}/rollback": {"response": {"rolled_back": "bool"}},
    },
    "idempotency": "надстройка хранит id команды в параметре элемента NB_CommandId (Extensible Storage или "
                   "общий параметр); повтор команды находит элемент и обновляет его, а не создаёт новый",
    "transactions": "один TransactionGroup на сессию, Transaction на пакет; commit → Assimilate()",
}


class RevitBackend:
    """Реализует протокол BIMBackend. dry_run=True — печать планируемых вызовов Revit API."""

    name = "revit"

    def __init__(self, *, dry_run: bool = True, echo: Callable[[str], None] | None = print):
        self.dry_run = dry_run
        self.echo = echo
        self.calls: list[str] = []
        self.levels_ft: dict[str, float] = {}
        self.walls: dict[str, dict[str, Any]] = {}
        self._n = 0

    def _emit(self, line: str) -> None:
        self.calls.append(line)
        if self.echo:
            self.echo(line)

    def begin(self, project_name: str) -> None:
        if not self.dry_run:
            raise NotImplementedError("шаг 2: подключение к Revit через надстройку (см. CONTRACT и гл. 13.1)")
        self._emit(f'// проект "{project_name}"')
        self._emit('var tg = new TransactionGroup(doc, "NormaBIM import"); tg.Start();')
        self._emit('var t = new Transaction(doc, "NormaBIM batch 1"); t.Start();')

    def apply(self, command: BIMCommand) -> BIMResult:
        if not self.dry_run:
            raise NotImplementedError("шаг 2: выполнение команды в Revit")
        line = self.plan(command)
        self._emit(line)
        self._n += 1
        return BIMResult(command.id, True, f"dry-{self._n}", "planned")

    def commit(self) -> dict[str, Any]:
        if not self.dry_run:
            raise NotImplementedError("шаг 2")
        self._emit("t.Commit(); tg.Assimilate();")
        return {"planned_calls": self._n, "dry_run": True}

    # ---------------------------------------------------------------- команда → вызов Revit API
    @staticmethod
    def _xyz(p: dict, z: float = 0.0) -> str:
        return f"new XYZ({m2ft(p['x']):.3f}, {m2ft(p['y']):.3f}, {z:.3f})"

    def plan(self, c: BIMCommand) -> str:
        p = c.params
        if c.op == "create_level":
            z = m2ft(p["elevation_m"])
            self.levels_ft[p["name"]] = z
            return f'Level.Create(doc, {z:.3f}).Name = "{p["name"]}";  // {p["elevation_m"]:g} м'
        if c.op == "create_grid":
            return (f'Grid.Create(doc, Line.CreateBound({self._xyz(p["start"])}, {self._xyz(p["end"])}))'
                    f'.Name = "{p["name"]}";')
        if c.op == "create_wall":
            self.walls[c.id] = p
            wt = f'WallType["NB {p["kind"]} {round(p["thickness_m"] * 1000)}"]'
            return (f'Wall.Create(doc, Line.CreateBound({self._xyz(p["start"])}, {self._xyz(p["end"])}), {wt}.Id, '
                    f'level["{p["level"]}"].Id, {m2ft(p["height_m"]):.3f}, 0.0, false, '
                    f'{"true" if p["load_bearing"] else "false"});')
        if c.op == "create_opening":
            w = self.walls.get(p["wall"])
            if w is None:
                return f"// {c.id}: стена {p['wall']} ещё не создана"
            s, e = w["start"], w["end"]
            L = math.hypot(e["x"] - s["x"], e["y"] - s["y"])
            t = (p["offset_m"] + p["width_m"] / 2) / L
            mid = {"x": s["x"] + (e["x"] - s["x"]) * t, "y": s["y"] + (e["y"] - s["y"]) * t}
            fam = "Окно" if p["kind"] == "window" else "Дверь"
            sym = f'Symbol["NB {fam} {round(p["width_m"] * 1000)}x{round(p["height_m"] * 1000)}"]'
            z = self.levels_ft.get(w["level"], 0.0) + m2ft(p["sill_m"])
            return (f'doc.Create.NewFamilyInstance({self._xyz(mid, z)}, {sym}, wall["{p["wall"]}"], '
                    f'level["{w["level"]}"], StructuralType.NonStructural);')
        if c.op == "create_floor":
            loop = ", ".join(self._xyz(q) for q in p["boundary"])
            return (f'Floor.Create(doc, Loops({loop}), FloorType["NB Плита {round(p["thickness_m"] * 1000)}"].Id, '
                    f'level["{p["level"]}"].Id, true, null, 0.0);')
        if c.op == "create_column":
            a, b = p["section_m"]
            return (f'doc.Create.NewFamilyInstance({self._xyz(p)}, Symbol["NB Колонна {round(a * 1000)}x{round(b * 1000)}"], '
                    f'level["{p["level"]}"], StructuralType.Column);')
        if c.op == "create_foundation":
            if p["kind"] == "pad":
                return (f'doc.Create.NewFamilyInstance({self._xyz(p["at"], -m2ft(p["depth_m"]))}, '
                        f'Symbol["NB Столбчатый {round(p["width_m"] * 1000)}"], level["{p["level"]}"], StructuralType.Footing);')
            if p["kind"] == "strip":
                return f'WallFoundation.Create(doc, WallFoundationType["NB Лента {round(p["width_m"] * 1000)}"].Id, wall["{p["host"]}"].Id);'
            loop = ", ".join(self._xyz(q) for q in p.get("boundary") or [])
            return (f'Floor.Create(doc, Loops({loop}), FloorType["NB Фундаментная плита {round(p["width_m"] * 1000)}"].Id, '
                    f'level["{p["level"]}"].Id, true, null, 0.0);  // тип с IsFoundationSlab = true, низ на -{p["depth_m"]:g} м')
        if c.op == "create_room":
            poly = p["polygon"]
            cx = sum(q["x"] for q in poly) / len(poly)
            cy = sum(q["y"] for q in poly) / len(poly)
            return f'doc.Create.NewRoom(level["{p["level"]}"], new UV({m2ft(cx):.3f}, {m2ft(cy):.3f})).Name = "{p["name"]}";'
        if c.op == "set_parameter":
            v = p["value"]
            v_s = f'"{v}"' if isinstance(v, str) else str(v)
            return f'element["{p["element"]}"].LookupParameter("{p["name"]}").Set({v_s});'
        return f"// неизвестная операция {c.op}"
