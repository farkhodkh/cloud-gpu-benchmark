# ch16/lab16_3_revit_step2.py
"""Лаба 16.3. Что меняется на шаге 2: тот же конвейер, но вместо MockBackend — RevitBackend(dry_run=True).
Конвейер не меняется ни строкой: меняется только объект backend. Плюс автоматическая проверка критериев приёмки
пакета, которые должны выполняться до передачи в Revit.

  python ch16/lab16_3_revit_step2.py
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.bim import MockBackend, RevitBackend, apply_all, check_commands, to_wire  # noqa: E402
from bimai.evals.suite import estimate_arithmetic_ok  # noqa: E402
from bimai.interfaces import BIMBackend  # noqa: E402
from bimai.pipeline import run  # noqa: E402
from bimai.services.resources import make_retriever  # noqa: E402

OUT = Path("runs/ch16/revit")
TEXT = "Жилой дом 9 этажей в Казани, 36×14 м, монолитный каркас, суглинок"


def main() -> None:
    retriever = make_retriever("bm25")
    rb = RevitBackend(dry_run=True, echo=None)
    print("RevitBackend реализует BIMBackend:", isinstance(rb, BIMBackend))
    res = run(TEXT, llm=None, retriever=retriever, backend=rb, out_dir=OUT)
    pkg = res.package
    print(f"{res.status}: команд {len(pkg.bim_commands)}, запланировано вызовов Revit API {len(rb.calls)}")
    print("этап bim в трассе:", res.trace[3]["detail"])

    api = re.compile(r"(TransactionGroup|Transaction|Level\.Create|Grid\.Create|Wall\.Create|Floor\.Create|"
                     r"WallFoundation\.Create|NewFamilyInstance|NewRoom|LookupParameter|Commit)")
    kinds = Counter(m.group(1) for line in rb.calls if (m := api.search(line)))
    print("поток вызовов:", dict(kinds.most_common()))
    print("\nпервые строки revit_dryrun.cs.txt:")
    for line in rb.calls[:6]:
        print("  " + line[:150])
    wall = next(c for c in pkg.bim_commands if c.op == "create_wall")
    print("\nкоманда в формате моста (метры → футы):")
    print("  было: ", json.dumps(wall.params, ensure_ascii=False)[:150])
    print("  стало:", json.dumps(to_wire(wall)["params"], ensure_ascii=False)[:150])
    (OUT / "commands_ft.json").write_text(json.dumps([to_wire(c) for c in pkg.bim_commands], ensure_ascii=False),
                                          encoding="utf-8")

    # критерии приёмки пакета (до Revit): всё проверяется кодом
    mock = MockBackend()
    first = apply_all(mock, pkg.bim_commands, "приёмка")
    second = apply_all(mock, pkg.bim_commands, "приёмка, повтор")
    ids = [c.id for c in pkg.bim_commands]
    dims = [c for c in pkg.bim_commands if c.op == "create_level" and c.params["name"] == "L2"][0]
    crit = {
        "команды проходят check_commands без ошибок": not [i for i in check_commands(pkg.bim_commands)
                                                          if i.severity == "error"],
        "id команд уникальны и стабильны": len(ids) == len(set(ids)),
        "повторное применение не создаёт дублей (идемпотентность)": second["created"] == 0 and second["failed"] == 0,
        "все проверки основания p/R ≤ 1": all(c.ok for c in pkg.loads.foundation_checks),
        "каждое требование нормы со ссылкой на пункт": all(r.citations for r in pkg.spec.requirements),
        "арифметика сметы сходится (НР 12 %, СП 8 %, НДС 22 %)": estimate_arithmetic_ok(pkg.estimate),
        "перевод единиц: отметка L2 3 м = 9.843 фут": abs(to_wire(dims)["params"]["elevation_ft"] - 3 / 0.3048) < 1e-3,
        "открытые вопросы вынесены человеку": bool(pkg.spec.open_questions),
    }
    print(f"\nкритерии приёмки (Mock: создано {first['created']}, при повторе создано {second['created']}):")
    for k, v in crit.items():
        print(f"  [{'x' if v else ' '}] {k}")
    print(f"итого: {sum(crit.values())}/{len(crit)}")
    try:
        RevitBackend(dry_run=False).begin("NormaBIM")
    except NotImplementedError as e:
        print("\nRevitBackend(dry_run=False):", e)


if __name__ == "__main__":
    main()
