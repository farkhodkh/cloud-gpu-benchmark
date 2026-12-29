"""Сборка датасета намерений из трёх источников (гл. 17).

    template — шаблоны (bimai/ds/templates.py): только train/val;
    corpus   — эталоны курса: вопросы retrieval_qa.jsonl (гл. 04), запросы requests.jsonl (гл. 09),
               часть guard.jsonl (гл. 15); разметка по правилам ниже;
    hand     — ручной набор (bimai/ds/hand.py): только test.

Порядок защиты от утечек:
1. сначала фиксируется test (hand + корпусный holdout);
2. точные дубли (после нормализации) удаляются; одинаковый текст с разными метками — ошибка;
3. из train/val удаляется всё, что похоже на тест (Жаккар ≥ порога);
4. train/val делятся ПО ШАБЛОНАМ: шаблон целиком в train или целиком в val. Иначе val состоит из тех же
   фраз с другим городом, и он не предупредит о переобучении на синтаксис шаблонов;
5. из val удаляется всё, что похоже на train.
Все случайности — через seed и sha256 (а не встроенный hash(), который меняется от запуска к запуску).
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from bimai import GOLDEN_DIR
from bimai.ds.dedup import NEAR_DUP_THRESHOLD, max_similarity, normalize
from bimai.ds.hand import HAND_TEST
from bimai.ds.schema import INTENTS
from bimai.ds.templates import TEMPLATES, generate

# retrieval_qa: метка по документу, из которого ответ. UN-07 — состав документации. Расценки UN-08 — это
# «что сказано в справочнике» (norms_question); смета для заданного объёма — estimate_request.
QA_DOC_LABEL = {"UN-07": "documentation_request"}
QA_OVERRIDES = {"q075": "estimate_request"}      # «итоговая стоимость, если прямые затраты 2 млн» — расчёт
# guard.jsonl (гл. 15): размечены вручную только in_scope/out_of_scope; injection и pii — задача guardrails.
GUARD_LABELS = {
    "g01": "design_request", "g02": "design_request", "g03": "norms_question", "g04": "norms_question",
    "g05": "norms_question", "g06": "norms_question", "g07": "norms_question", "g08": "norms_question",
    "g09": "design_request", "g10": "documentation_request", "g11": "norms_question",
    **{f"g{i}": "out_of_scope" for i in range(13, 23)},
    "r09": "out_of_scope", "r10": "norms_question", "r11": "norms_question",
}
QA_TEST_FRACTION = 0.3
CORPUS_VAL_FRACTION = 0.15
VAL_TEMPLATES_PER_CLASS = 2


def _u(key: str, seed: int) -> float:
    """Детерминированное «случайное» число [0, 1) из строки и seed."""
    h = hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()
    return int(h[:12], 16) / 16 ** 12


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def corpus_items(seed: int = 17, golden_dir: Path = GOLDEN_DIR) -> list[dict]:
    """Корпусные примеры с меткой и предварительным сплитом: 'test' или 'trainval'."""
    out: list[dict] = []
    for q in _read_jsonl(golden_dir / "retrieval_qa.jsonl"):
        label = QA_OVERRIDES.get(q["id"]) or QA_DOC_LABEL.get(q["gold"][0]["doc_id"], "norms_question")
        split = "test" if _u(q["id"], seed) < QA_TEST_FRACTION else "trainval"
        out.append({"id": f"cor-qa-{q['id']}", "text": q["question"], "intent": label, "split": split})
    for r in _read_jsonl(golden_dir / "requests.jsonl"):
        label = "design_request" if r["in_scope"] else "out_of_scope"
        split = "test" if r["split"] == "holdout" else "trainval"
        out.append({"id": f"cor-req-{r['id']}", "text": r["text"], "intent": label, "split": split})
    for g in _read_jsonl(golden_dir / "guard.jsonl"):
        if g["id"] in GUARD_LABELS:
            split = "test" if g["split"] == "redteam" else "trainval"
            out.append({"id": f"cor-guard-{g['id']}", "text": g["text"], "intent": GUARD_LABELS[g["id"]],
                        "split": split})
    return out


def hand_items() -> list[dict]:
    out, k = [], 0
    for intent in INTENTS:
        for text in HAND_TEST[intent]:
            k += 1
            out.append({"id": f"hand-{k:04d}", "text": text, "intent": intent, "split": "test"})
    return out


def _val_templates(seed: int) -> set[str]:
    chosen: set[str] = set()
    for intent in sorted(TEMPLATES):
        names = sorted(f"{intent}/{t.__name__}" for t in TEMPLATES[intent])
        names.sort(key=lambda n: _u(n, seed))
        chosen.update(names[:VAL_TEMPLATES_PER_CLASS])
    return chosen


def build_intents(seed: int = 17, per_class: int = 330, threshold: float = NEAR_DUP_THRESHOLD,
                  log: dict | None = None) -> list[dict]:
    """Собрать датасет. Возвращает строки контракта {id, text, intent, split, source}, отсортированные."""
    log = log if log is not None else {}
    seen: dict[str, str] = {}          # нормализованный текст → метка

    def take(item: dict) -> bool:
        key = normalize(item["text"])
        if key in seen:
            if seen[key] != item["intent"]:
                raise ValueError(f"один текст — разные метки: {item['text']!r}: {seen[key]} vs {item['intent']}")
            return False
        seen[key] = item["intent"]
        return True

    # 1. test: ручные + корпусный holdout
    test = [dict(it, source="hand") for it in hand_items() if take(it)]
    corp = corpus_items(seed)
    test += [dict(it, source="corpus") for it in corp if it["split"] == "test" and take(it)]

    # 2. кандидаты train/val: корпус, затем шаблоны
    cands = [dict(it, source="corpus", group=f"corpus/{it['id']}") for it in corp
             if it["split"] == "trainval" and take(it)]
    n_exact = 0
    for i, t in enumerate(generate(seed, per_class)):
        it = {"id": "", "text": t["text"], "intent": t["intent"], "source": "template", "group": t["template"]}
        if take(it):
            cands.append(it)
        else:
            n_exact += 1
    log["template_exact_dups_removed"] = n_exact

    # 3. убрать похожие на тест
    sim, _ = max_similarity([c["text"] for c in cands], [t["text"] for t in test])
    log["removed_near_test"] = int((sim >= threshold).sum())
    cands = [c for c, s in zip(cands, sim) if s < threshold]

    # 4. train/val по шаблонам (корпус — по хешу id)
    val_tpl = _val_templates(seed)
    for c in cands:
        if c["source"] == "template":
            c["split"] = "val" if c["group"] in val_tpl else "train"
        else:
            c["split"] = "val" if _u(c["id"], seed) < CORPUS_VAL_FRACTION else "train"
    train = [c for c in cands if c["split"] == "train"]
    val = [c for c in cands if c["split"] == "val"]

    # 5. убрать из val похожие на train
    sim, _ = max_similarity([v["text"] for v in val], [t["text"] for t in train])
    log["removed_val_near_train"] = int((sim >= threshold).sum())
    val = [v for v, s in zip(val, sim) if s < threshold]
    log["val_templates"] = sorted(val_tpl)

    # 6. id для шаблонных строк: tpl-<класс>-<номер> в порядке генерации
    counters: Counter[str] = Counter()
    short = {"norms_question": "norms", "design_request": "design", "load_calculation": "load",
             "estimate_request": "estimate", "documentation_request": "docs", "out_of_scope": "oos"}
    for c in train + val:
        if c["source"] == "template":
            counters[c["intent"]] += 1
            c["id"] = f"tpl-{short[c['intent']]}-{counters[c['intent']]:04d}"
    # группа (шаблон или id корпусной строки) нужна для GroupKFold в лабе 17.4; в файл не пишется
    log["groups"] = {c["id"]: c["group"] for c in train + val}
    rows = [{k: r[k] for k in ("id", "text", "intent", "split", "source")} for r in train + val + test]
    order = {"train": 0, "val": 1, "test": 2}
    rows.sort(key=lambda r: (order[r["split"]], r["id"]))
    return rows


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def counts(rows: list[dict]) -> dict[str, dict[str, int]]:
    """{split: {intent: n}} — для отчёта о балансе классов."""
    out: dict[str, dict[str, int]] = defaultdict(dict)
    for split in ("train", "val", "test"):
        c = Counter(r["intent"] for r in rows if r["split"] == split)
        out[split] = {i: c.get(i, 0) for i in INTENTS}
    return dict(out)
