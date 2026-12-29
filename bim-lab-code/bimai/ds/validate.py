"""Проверки датасета намерений (гл. 17). Один вызов — все правила контракта из брифа курса.

    from bimai.ds.validate import validate_intents
    report = validate_intents(rows)          # dict с числами; при нарушении — DatasetError со списком причин
"""
from __future__ import annotations

from collections import Counter

from pydantic import ValidationError

from bimai.ds.dedup import NEAR_DUP_THRESHOLD, max_similarity, normalize
from bimai.ds.schema import INTENTS, SPLITS, IntentRecord

MIN_TOTAL = 1500
MIN_TEST = 150
TEST_SOURCES = {"hand", "corpus"}


class DatasetError(ValueError):
    def __init__(self, problems: list[str]):
        super().__init__("датасет не прошёл проверку:\n- " + "\n- ".join(problems))
        self.problems = problems


def balance(rows: list[dict]) -> dict:
    """Баланс классов: число и доля по сплитам + отношение самого частого класса к самому редкому."""
    out = {}
    for split in SPLITS:
        c = Counter(r["intent"] for r in rows if r["split"] == split)
        n = sum(c.values())
        counts = {i: c.get(i, 0) for i in INTENTS}
        nz = [v for v in counts.values() if v]
        out[split] = {"n": n, "counts": counts,
                      "share": {i: round(v / n, 3) if n else 0.0 for i, v in counts.items()},
                      "imbalance_ratio": round(max(nz) / min(nz), 2) if nz else None}
    return out


def validate_intents(rows: list[dict], threshold: float = NEAR_DUP_THRESHOLD, strict: bool = True) -> dict:
    problems: list[str] = []

    # 1. схема
    for r in rows:
        try:
            IntentRecord(**r)
        except ValidationError as e:
            problems.append(f"схема {r.get('id')}: {e.errors()[0]['msg']}")
    ids = [r.get("id") for r in rows]
    dup_ids = [k for k, v in Counter(ids).items() if v > 1]
    if dup_ids:
        problems.append(f"повторяющиеся id: {dup_ids[:5]}")

    by = {s: [r for r in rows if r.get("split") == s] for s in SPLITS}
    # 2. размеры и набор меток
    if len(rows) < MIN_TOTAL:
        problems.append(f"строк {len(rows)} < {MIN_TOTAL}")
    if len(by["test"]) < MIN_TEST:
        problems.append(f"test {len(by['test'])} < {MIN_TEST}")
    for s in SPLITS:
        missing = set(INTENTS) - {r["intent"] for r in by[s]}
        if missing:
            problems.append(f"в {s} нет классов {sorted(missing)}")
    # 3. источники теста
    bad_src = Counter(r["source"] for r in by["test"] if r["source"] not in TEST_SOURCES)
    if bad_src:
        problems.append(f"в test недопустимые источники: {dict(bad_src)}")

    # 4. точные дубли (после нормализации) во всём датасете
    norm = Counter(normalize(r["text"]) for r in rows)
    exact = [t for t, v in norm.items() if v > 1]
    if exact:
        problems.append(f"точных дублей: {len(exact)}, например {exact[:3]}")

    # 5. почти-дубли между сплитами
    leaks: dict[str, int] = {}
    worst: dict[str, float] = {}
    for a, b in (("train", "test"), ("val", "test"), ("val", "train")):
        sim, _ = max_similarity([r["text"] for r in by[a]], [r["text"] for r in by[b]])
        leaks[f"{a}~{b}"] = int((sim >= threshold).sum())
        worst[f"{a}~{b}"] = round(float(sim.max()) if len(sim) else 0.0, 3)
        if leaks[f"{a}~{b}"]:
            problems.append(f"почти-дублей {a}~{b} (Жаккар ≥ {threshold}): {leaks[f'{a}~{b}']}")

    report = {
        "n": len(rows), "splits": {s: len(v) for s, v in by.items()},
        "sources": {s: dict(Counter(r["source"] for r in v)) for s, v in by.items()},
        "balance": balance(rows), "near_dup_threshold": threshold,
        "near_dup_pairs": leaks, "max_cross_split_jaccard": worst, "exact_dups": len(exact),
        "problems": problems,
    }
    if problems and strict:
        raise DatasetError(problems)
    return report
