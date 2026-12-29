"""MockBackend — BIM-движок в памяти (гл. 13). Реализует протокол BIMBackend из bimai.interfaces.

Ведёт себя как упрощённый Revit: транзакция (begin/commit), элементы с числовыми ElementId,
проверка зависимостей. Главное свойство — идемпотентность: команда с тем же id и теми же параметрами
ничего не меняет, с другими параметрами — обновляет элемент, а не создаёт второй.
"""
from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any

from bimai.interfaces import BIMResult
from bimai.schemas import BIMCommand


class MockBackend:
    name = "mock"

    def __init__(self) -> None:
        self.elements: dict[str, dict[str, Any]] = {}   # id команды → {element_id, op, params, parameters, version}
        self.project: str | None = None
        self.history: list[dict[str, Any]] = []
        self._next_id = 100_001                          # как ElementId в Revit: просто растущее число
        self._tx: dict[str, Any] | None = None
        self._snapshot: dict[str, dict[str, Any]] | None = None

    # ---------------------------------------------------------------- транзакция
    def begin(self, project_name: str) -> None:
        if self._tx is not None:
            raise RuntimeError("транзакция уже открыта")
        self.project = project_name
        self._snapshot = copy.deepcopy(self.elements)
        self._tx = {"created": 0, "updated": 0, "unchanged": 0, "failed": 0, "by_op": Counter(), "errors": []}

    def rollback(self) -> None:
        if self._tx is None:
            raise RuntimeError("нет открытой транзакции")
        self.elements = self._snapshot or {}
        self._tx = self._snapshot = None

    def commit(self) -> dict[str, Any]:
        if self._tx is None:
            raise RuntimeError("нет открытой транзакции")
        stats = {k: self._tx[k] for k in ("created", "updated", "unchanged", "failed")}
        stats["by_op"] = dict(self._tx["by_op"])
        stats["errors"] = self._tx["errors"][:10]
        stats["elements_total"] = len(self.elements)
        self.history.append(stats)
        self._tx = self._snapshot = None
        return stats

    # ---------------------------------------------------------------- команды
    def apply(self, command: BIMCommand) -> BIMResult:
        if self._tx is None:
            raise RuntimeError("вызовите begin() перед apply()")
        missing = [d for d in command.depends_on if d not in self.elements]
        if missing:
            return self._fail(command, f"нет зависимостей: {missing}")
        if command.op == "set_parameter":
            target = self.elements.get(command.params.get("element", ""))
            if target is None:
                return self._fail(command, f"элемент {command.params.get('element')} не найден")
            target["parameters"][command.params["name"]] = command.params["value"]
        el = self.elements.get(command.id)
        if el is not None and el["op"] != command.op:
            return self._fail(command, f"id {command.id} уже занят элементом типа {el['op']}")
        self._tx["by_op"][command.op] += 1
        if el is not None and el["params"] == command.params:
            self._tx["unchanged"] += 1
            return BIMResult(command.id, True, el["element_id"], "unchanged")
        if el is not None:
            el["params"] = copy.deepcopy(command.params)
            el["version"] += 1
            self._tx["updated"] += 1
            return BIMResult(command.id, True, el["element_id"], "updated")
        eid = str(self._next_id)
        self._next_id += 1
        self.elements[command.id] = {"element_id": eid, "op": command.op, "params": copy.deepcopy(command.params),
                                     "parameters": {}, "version": 1}
        self._tx["created"] += 1
        return BIMResult(command.id, True, eid, "created")

    def _fail(self, command: BIMCommand, msg: str) -> BIMResult:
        assert self._tx is not None
        self._tx["failed"] += 1
        self._tx["errors"].append(f"{command.id}: {msg}")
        return BIMResult(command.id, False, None, msg)

    # ---------------------------------------------------------------- выгрузка
    def to_dict(self) -> dict[str, Any]:
        return {"project": self.project, "elements": self.elements, "history": self.history}

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")


def apply_all(backend, commands: list[BIMCommand], project: str) -> dict[str, Any]:
    """begin → apply каждой команды → commit. Работает с любым BIMBackend."""
    backend.begin(project)
    for c in commands:
        backend.apply(c)
    return backend.commit()
