"""Датасет намерений и пайплайн подготовки данных (гл. 17)."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.ds import CLAUSES_PATH, INTENTS_PATH, load_clauses_table, load_intents  # noqa: E402
from bimai.ds.build import build_intents  # noqa: E402
from bimai.ds.dedup import NEAR_DUP_THRESHOLD, jaccard_matrix, max_similarity, normalize  # noqa: E402
from bimai.ds.hand import HAND_TEST  # noqa: E402
from bimai.ds.schema import INTENTS, LABEL2ID, IntentRecord  # noqa: E402
from bimai.ds.templates import TEMPLATES, generate, noisify, plural  # noqa: E402
from bimai.ds.validate import DatasetError, validate_intents  # noqa: E402


@pytest.fixture(scope="module")
def rows():
    return [json.loads(line) for line in INTENTS_PATH.read_text(encoding="utf-8").splitlines()]


def by_split(rows, split):
    return [r for r in rows if r["split"] == split]


# ---------------------------------------------------------------- контракт файла


def test_schema_every_row(rows):
    for r in rows:
        IntentRecord(**r)
    assert len({r["id"] for r in rows}) == len(rows)


def test_label_set_and_order():
    assert INTENTS == ("norms_question", "design_request", "load_calculation", "estimate_request",
                       "documentation_request", "out_of_scope")
    assert [LABEL2ID[i] for i in INTENTS] == list(range(6))


def test_every_split_has_every_label(rows):
    for split in ("train", "val", "test"):
        assert {r["intent"] for r in by_split(rows, split)} == set(INTENTS), split


def test_sizes(rows):
    assert len(rows) >= 1500
    assert len(by_split(rows, "test")) >= 150
    assert len(by_split(rows, "val")) >= 150


def test_test_only_hand_and_corpus(rows):
    assert {r["source"] for r in by_split(rows, "test")} <= {"hand", "corpus"}
    assert {r["source"] for r in rows if r["source"] == "hand"} and all(
        r["split"] == "test" for r in rows if r["source"] == "hand")


def test_hand_set_is_large_and_in_test(rows):
    assert sum(len(v) for v in HAND_TEST.values()) >= 150
    assert all(len(HAND_TEST[i]) >= 25 for i in INTENTS)
    hand = [r for r in rows if r["source"] == "hand"]
    assert len(hand) == sum(len(v) for v in HAND_TEST.values())


# ---------------------------------------------------------------- утечки


def test_no_exact_duplicates(rows):
    c = Counter(normalize(r["text"]) for r in rows)
    assert [t for t, n in c.items() if n > 1] == []


@pytest.mark.parametrize("a,b", [("train", "test"), ("val", "test"), ("val", "train")])
def test_no_near_duplicates_across_splits(rows, a, b):
    sim, idx = max_similarity([r["text"] for r in by_split(rows, a)], [r["text"] for r in by_split(rows, b)])
    assert float(sim.max()) < NEAR_DUP_THRESHOLD


def test_train_val_split_by_template(rows):
    # шаблон целиком в одном сплите: проверяем через сборку с логом
    log = {}
    build_intents(log=log)
    assert len(log["val_templates"]) == 2 * len(TEMPLATES)


def test_validator_catches_leak_and_bad_label(rows):
    bad = [dict(r) for r in rows]
    victim = next(r for r in bad if r["split"] == "test")
    leak = next(r for r in bad if r["split"] == "train")
    leak["text"] = victim["text"] + "!"               # почти-дубль теста в train
    bad[0] = dict(bad[0], intent="smalltalk")
    with pytest.raises(DatasetError) as e:
        validate_intents(bad)
    msg = "\n".join(e.value.problems)
    assert "схема" in msg and "точных дублей" in msg


def test_validator_near_dup_detected():
    a = ["Посчитай нагрузку на фундамент дома 9 этажей в Казани"]
    b = ["посчитай нагрузку на фундамент дома 9 этажей в казани!!", "рецепт борща"]
    m = jaccard_matrix(a, b)
    assert m[0, 0] == pytest.approx(1.0) and m[0, 1] < 0.1


# ---------------------------------------------------------------- баланс и воспроизводимость


def test_class_balance_report(rows):
    rep = validate_intents(rows)
    assert rep["problems"] == []
    for split in ("train", "val", "test"):
        # перекос не больше 2× — иначе нужна балансировка (class_weight), лаба 17.4
        assert rep["balance"][split]["imbalance_ratio"] <= 2.5, rep["balance"][split]


def test_build_is_deterministic_and_matches_file(rows):
    assert build_intents(seed=17) == rows
    assert build_intents(seed=18) != rows


def test_generator_rich_and_seeded():
    g1, g2 = generate(1, 50), generate(1, 50)
    assert g1 == g2
    texts = [x["text"] for x in generate(17, 330)]
    assert len(set(texts)) / len(texts) > 0.85          # шаблоны не повторяют одно и то же
    assert sum(len(v) for v in TEMPLATES.values()) >= 72


def test_plural_and_noise():
    assert [plural(n, "этаж", "этажа", "этажей") for n in (1, 3, 5, 11, 21, 22, 112)] == \
        ["этаж", "этажа", "этажей", "этажей", "этаж", "этажа", "этажей"]
    import random
    assert noisify("Жилой дом", random.Random(0)) == noisify("Жилой дом", random.Random(0))


# ---------------------------------------------------------------- таблицы


def test_load_intents_frame():
    df = load_intents()
    assert list(df.columns[:5]) == ["id", "text", "intent", "split", "source"]
    assert df["label"].between(0, 5).all()


def test_clauses_parquet():
    assert CLAUSES_PATH.exists()
    df = load_clauses_table()
    assert len(df) == 245 and df["topic"].nunique() == 9
    assert {"n_chars", "n_numbers", "has_table", "has_formula", "depth"} <= set(df.columns)
    assert df["has_table"].any() and (df["n_chars"] > 0).all()
    assert np.issubdtype(df["n_chars"].dtype, np.unsignedinteger)


def test_prepare_cli_manifest(tmp_path):
    from bimai.ds.prepare import main, sha256_file
    assert main(["--out", str(tmp_path / "p")]) == 0
    m = json.loads((tmp_path / "p" / "manifest.json").read_text(encoding="utf-8"))
    for rel, meta in m["files"].items():
        assert sha256_file(tmp_path / "p" / rel) == meta["sha256"]
    assert m["stats"]["near_dup_pairs"] == {"train~test": 0, "val~test": 0, "val~train": 0}
    lm = json.loads((tmp_path / "p" / "pytorch" / "label_map.json").read_text(encoding="utf-8"))
    assert lm["label2id"]["out_of_scope"] == 5
    assert (tmp_path / "p" / "hf" / "data" / "validation.parquet").exists()


# ---------------------------------------------------------------- маршрутизатор (Capstone)


def test_router_quality_save_load(tmp_path):
    from sklearn.metrics import f1_score

    from bimai.ds.router import HANDLERS, IntentRouter, make_intent_pipeline
    df = load_intents()
    tr, te = df[df.split != "test"], df[df.split == "test"]
    router = IntentRouter(make_intent_pipeline().fit(tr.text, tr.intent), threshold=0.5)
    assert f1_score(te.intent, router.pipeline.predict(te.text), average="macro") > 0.8
    router.save(tmp_path / "r.skops")
    loaded = IntentRouter.load(tmp_path / "r.skops", threshold=0.5)
    d = loaded.route("Что входит в раздел КР?")
    assert d.intent == "documentation_request" and d.handler == HANDLERS[d.intent] and not d.use_llm_fallback
    low = IntentRouter(loaded.pipeline, threshold=0.99).route("ну это самое")
    assert low.use_llm_fallback and low.handler == "llm_classify"
