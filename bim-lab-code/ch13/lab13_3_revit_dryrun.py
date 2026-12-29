# ch13/lab13_3_revit_dryrun.py
"""Лаба 13.3. «Сухой прогон» Revit: RevitBackend(dry_run=True) печатает вызовы Revit API, которые выполнит
адаптер на шаге 2, с переводом метров в футы. Revit не нужен. Плюс JSON для моста Python → Revit.

  python ch13/lab13_3_revit_dryrun.py
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.agents.sample import sample_design  # noqa: E402
from bimai.bim.commands import design_to_commands  # noqa: E402
from bimai.bim.mock import apply_all  # noqa: E402
from bimai.bim.revit_stub import CONTRACT, FT, RevitBackend, to_wire  # noqa: E402

OUT = Path("runs/ch13")
OUT.mkdir(parents=True, exist_ok=True)

spec, arch, struct, loads, est = sample_design()
cmds = design_to_commands(arch, struct, loads)

print(f"1 фут = {FT} м; 36 м = {36 / FT:.3f} фут; 3 м = {3 / FT:.3f} фут; 0.25 м = {0.25 / FT:.4f} фут\n")

# по одной команде каждого вида — с печатью
rb = RevitBackend(dry_run=True)
sample_ids = ["level:L2", "grid:1", "foundation:F-SLAB", "column:C-L1-2Б", "wall:W-L1-S", "floor:S-L2",
              "opening:WIN-L1-S-1", "opening:DR-L1-ENTRY", "room:R-L1-A1", "param:F-SLAB:NB_Utilization"]
by_id = {c.id: c for c in cmds}
for cid in ["level:L1", "wall:W-L1-E"]:     # от них зависят примеры: запомнить отметку уровня и стену двери
    rb.plan(by_id[cid])
apply_all(rb, [by_id[i] for i in sample_ids], "NormaBIM: Казань, 9 эт.")

# весь пакет — без печати, только статистика
rb_quiet = RevitBackend(dry_run=True, echo=None)
stats = apply_all(rb_quiet, cmds, "NormaBIM: Казань, 9 эт.")
api = re.compile(r"(Level\.Create|Grid\.Create|Wall\.Create|Floor\.Create|WallFoundation\.Create|NewFamilyInstance|"
                 r"NewRoom|LookupParameter)")
kinds = Counter(m.group(1) for line in rb_quiet.calls if (m := api.search(line)))
print(f"\nВесь пакет: {stats}\nвызовы Revit API: {dict(kinds.most_common())}")
(OUT / "revit_dryrun.cs.txt").write_text("\n".join(rb_quiet.calls), encoding="utf-8")

# JSON для моста
wire = [to_wire(c) for c in cmds]
(OUT / "commands_ft.json").write_text(json.dumps(wire, ensure_ascii=False, indent=1), encoding="utf-8")
print("\nКоманда в формате моста (футы):")
print(json.dumps(to_wire(by_id["wall:W-L1-S"]), ensure_ascii=False))
print("\nКонтракт моста:", CONTRACT["base_url"])
for ep in CONTRACT["endpoints"]:
    print("  ", ep)

# реальный режим ещё не реализован — и честно об этом говорит
try:
    RevitBackend(dry_run=False).begin("x")
except NotImplementedError as e:
    print("\ndry_run=False →", type(e).__name__ + ":", e)
