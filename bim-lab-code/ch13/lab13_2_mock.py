# ch13/lab13_2_mock.py
"""Лаба 13.2. MockBackend: применяем команды дважды (идемпотентность), меняем проект и применяем разницу,
выгружаем commands.json, model.json, пакет DesignPackage и SVG-план 1-го этажа в runs/ch13/.

  python ch13/lab13_2_mock.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.agents.sample import sample_design  # noqa: E402
from bimai.bim.commands import design_to_commands  # noqa: E402
from bimai.bim.mock import MockBackend, apply_all  # noqa: E402
from bimai.bim.svg import plan_svg  # noqa: E402
from bimai.bim.validate import check_commands, errors  # noqa: E402
from bimai.interfaces import BIMBackend  # noqa: E402
from bimai.schemas import DesignPackage  # noqa: E402

OUT = Path("runs/ch13")
OUT.mkdir(parents=True, exist_ok=True)

spec, arch, struct, loads, est = sample_design()
cmds = design_to_commands(arch, struct, loads)
assert not errors(check_commands(cmds)), "сначала исправьте ошибки (лаба 13.1)"

mock = MockBackend()
print("MockBackend реализует протокол BIMBackend:", isinstance(mock, BIMBackend))


def show(title: str, stats: dict) -> None:
    print(f"{title}: создано {stats['created']}, обновлено {stats['updated']}, без изменений {stats['unchanged']}, "
          f"ошибок {stats['failed']}, элементов в модели {stats['elements_total']}")


show("Прогон 1", apply_all(mock, cmds, "NormaBIM: Казань, 9 эт."))
first_ids = {k: v["element_id"] for k, v in mock.elements.items()}
show("Прогон 2 (те же команды)", apply_all(mock, cmds, "NormaBIM: Казань, 9 эт."))
print("ElementId не изменились:", first_ids == {k: v["element_id"] for k, v in mock.elements.items()})

# правка проекта: окна южного фасада шире (1.5 → 1.8 м); отправляем ВЕСЬ список снова
changed = [c.model_copy(deep=True) for c in cmds]
for c in changed:
    if c.op == "create_opening" and "-S-" in c.id and c.params["kind"] == "window":
        c.params["offset_m"] = round(c.params["offset_m"] - 0.15, 3)
        c.params["width_m"] = 1.8
assert not errors(check_commands(changed))
show("Прогон 3 (окна юга 1.8 м)", apply_all(mock, changed, "NormaBIM: Казань, 9 эт."))
el = mock.elements["opening:WIN-L1-S-1"]
print(f"opening:WIN-L1-S-1: ElementId {el['element_id']}, версия {el['version']}, ширина {el['params']['width_m']} м")
print("Параметр фундамента:", mock.elements["foundation:F-SLAB"]["parameters"])

# команда с несуществующей зависимостью не роняет транзакцию, а возвращает ok=False
mock.begin("проверка ошибок")
bad = cmds[-1].model_copy(update={"id": "param:X", "depends_on": ["floor:нет-такого"]})
r = mock.apply(bad)
mock.rollback()
print(f"Плохая команда: ok={r.ok}, сообщение: {r.message}")

# выгрузка
(OUT / "commands.json").write_text(json.dumps([c.model_dump() for c in cmds], ensure_ascii=False, indent=1),
                                   encoding="utf-8")
mock.save_json(OUT / "model.json")
pkg = DesignPackage(spec=spec, architecture=arch, structure=struct, loads=loads, estimate=est, bim_commands=cmds,
                    trace_id="lab13_2")
(OUT / "design_package.json").write_text(pkg.model_dump_json(), encoding="utf-8")
svg = plan_svg(cmds, "L1", title="NormaBIM — план 1-го этажа (L1), Казань, 36×14 м")
(OUT / "plan_L1.svg").write_text(svg, encoding="utf-8")
for p in sorted(OUT.iterdir()):
    print(f"  {p}: {p.stat().st_size / 1024:.1f} КБ")
