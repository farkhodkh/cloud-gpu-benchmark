# ch13/lab13_1_commands.py
"""Лаба 13.1. Проект гл. 12 → список BIMCommand → топологическая сортировка → проверка.
Затем портим команды пятью способами и смотрим, что валидатор ловит каждую ошибку до Revit.

  python ch13/lab13_1_commands.py
"""
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.agents.sample import sample_design  # noqa: E402
from bimai.bim.commands import design_to_commands, topo_sort  # noqa: E402
from bimai.bim.validate import check_commands  # noqa: E402


def report(issues) -> None:
    """Сводка: число ошибок по видам и первая ошибка каждого вида."""
    seen = {}
    for i in issues:
        seen.setdefault(i.code, []).append(i)
    for code, items in seen.items():
        print(f"  {code:<16} ×{len(items):<3} напр.: {items[0].command_id}: {items[0].message}")


spec, arch, struct, loads, est = sample_design()
cmds = design_to_commands(arch, struct, loads)
print(f"Команд: {len(cmds)}")
for op, n in Counter(c.op for c in cmds).items():
    print(f"  {op:<18}{n:>5}")
print("\nПервые команды и пример с зависимостями:")
for c in cmds[:3] + [next(c for c in cmds if c.op == "create_opening")]:
    print(f"  {c.id:<22} {c.op:<16} deps={c.depends_on} params={str(c.params)[:90]}")

issues = check_commands(cmds)
print(f"\nПроверка исходного списка: ошибок {len(issues)}")

# ---------------------------------------------------------------- порядок не важен на входе: сортировка вернёт его
shuffled = cmds[:]
random.Random(0).shuffle(shuffled)
resorted = topo_sort(shuffled)
pos = {c.id: i for i, c in enumerate(resorted)}
ok = all(pos[d] < pos[c.id] for c in resorted for d in c.depends_on)
print(f"После перемешивания и topo_sort все зависимости раньше зависимых: {ok}; "
      f"первые операции: {[c.op for c in resorted[:3]]}")

# ---------------------------------------------------------------- ломаем
print("\nИспорченные команды:")
broken = [c.model_copy(deep=True) for c in cmds]
by_id = {c.id: c for c in broken}
by_id["opening:WIN-L1-S-6"].params["offset_m"] = 35.5            # окно 1.5 м не влезает в стену 36 м
by_id["wall:W-L1-C1"].params["thickness_m"] = -0.2              # отрицательная толщина
by_id["room:R-L2-A1"].params["polygon"][0] = {"x": -3.0, "y": 0.125}   # помещение вылезло за контур
broken = [c for c in broken if c.id != "wall:W-L3-E"]            # удалили наружную стену L3
broken.append(cmds[0].model_copy())                              # дубль id level:L1
report(check_commands(broken))

# схема параметров проверяется отдельно от геометрии: исправим толщину и посмотрим геометрию
by_id["wall:W-L1-C1"].params["thickness_m"] = 0.2
print("\nПосле исправления толщины проверяется и геометрия:")
report(check_commands(broken))
