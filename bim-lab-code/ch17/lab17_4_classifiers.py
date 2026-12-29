# ch17/lab17_4_classifiers.py
"""Лаба 17.4. scikit-learn: классификатор намерений запросов и классификатор типа документа для пунктов норм.

Порядок: базовая линия → конвейер TF-IDF + линейная модель → честная кросс-валидация (GroupKFold по шаблонам)
и демонстрация утечки → подбор гиперпараметров (Grid / Randomized / Halving) → финальная оценка на test
один раз → матрица ошибок и разбор ошибок → несбалансированные классы → порог уверенности для маршрутизатора
→ сохранение (joblib и skops) → тип документа по тексту пункта (ColumnTransformer).

    python ch17/lab17_4_classifiers.py        # ~1–2 мин на CPU; модели в runs/ch17/
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.experimental import enable_halving_search_cv  # noqa: F401  (HalvingGridSearchCV пока экспериментальный)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import (GridSearchCV, GroupKFold, HalvingGridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils import resample

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.ds import INTENTS, load_clauses_table, load_intents  # noqa: E402
from bimai.ds.build import build_intents  # noqa: E402
from bimai.ds.router import IntentRouter, make_intent_pipeline  # noqa: E402

OUT = Path("runs/ch17")
SHORT = {"norms_question": "norms", "design_request": "design", "load_calculation": "load",
         "estimate_request": "estim", "documentation_request": "docs", "out_of_scope": "oos"}
F1 = "f1_macro"


def mf1(y, p) -> float:
    return f1_score(y, p, average="macro")


def print_cm(y, p, labels=INTENTS) -> None:
    cm = confusion_matrix(y, p, labels=list(labels))
    names = [SHORT.get(x, x)[:7] for x in labels]
    print(" " * 9 + "".join(f"{n:>8}" for n in names) + "   ← предсказано")
    for n, row in zip(names, cm):
        print(f"{n:>8} " + "".join(f"{v:>8}" for v in row))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_intents()
    log: dict = {}
    assert build_intents(log=log) == df[["id", "text", "intent", "split", "source"]].to_dict("records")
    df["group"] = df["id"].map(log["groups"])                   # шаблон, из которого получена строка
    tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    print(f"train {len(tr)}, val {len(va)}, test {len(te)}; групп (шаблонов + корпусных строк) в train: "
          f"{tr['group'].nunique()}")

    # ------------------------------------------------------------ 1. базовые линии
    print("\n== 1. Базовые линии (val) ==")
    dummy = DummyClassifier(strategy="most_frequent").fit(tr.text, tr.intent)
    print(f"самый частый класс:      macro-F1 {mf1(va.intent, dummy.predict(va.text)):.3f}")
    base = make_intent_pipeline().fit(tr.text, tr.intent)
    print(f"TF-IDF + LogReg (база):  macro-F1 {mf1(va.intent, base.predict(va.text)):.3f}")
    svc = Pipeline([("features", make_intent_pipeline().named_steps["features"]),
                    ("clf", LinearSVC(C=0.5, class_weight="balanced"))]).fit(tr.text, tr.intent)
    print(f"TF-IDF + LinearSVC:      macro-F1 {mf1(va.intent, svc.predict(va.text)):.3f}")
    word_only = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                          ("clf", LogisticRegression(alpha=0.1, max_iter=3000, class_weight="balanced"))])
    word_only.fit(tr.text, tr.intent)
    print(f"только слова (без char): macro-F1 {mf1(va.intent, word_only.predict(va.text)):.3f}")

    # ------------------------------------------------------------ 2. утечка в кросс-валидации
    print("\n== 2. Утечка: случайные фолды против групповых ==")
    pipe = make_intent_pipeline()
    t = time.perf_counter()
    leaky = cross_val_score(pipe, tr.text, tr.intent, cv=StratifiedKFold(5, shuffle=True, random_state=17),
                            scoring=F1, n_jobs=-1)
    honest = cross_val_score(pipe, tr.text, tr.intent, cv=GroupKFold(5), groups=tr.group, scoring=F1, n_jobs=-1)
    print(f"StratifiedKFold (случайно): {leaky.mean():.3f} ± {leaky.std():.3f}   ← завышено")
    print(f"GroupKFold по шаблонам:     {honest.mean():.3f} ± {honest.std():.3f}")
    print(f"val (новые шаблоны):        {mf1(va.intent, base.predict(va.text)):.3f}; "
          f"test (люди):  {mf1(te.intent, base.predict(te.text)):.3f}   ({time.perf_counter() - t:.1f} с)")

    # вторая, «классическая» утечка: TF-IDF обучен на всех текстах, включая test
    vec_all = make_intent_pipeline().named_steps["features"].fit(pd.concat([tr.text, te.text]))
    clf = LogisticRegression(alpha=0.1, max_iter=3000, class_weight="balanced").fit(vec_all.transform(tr.text), tr.intent)
    print(f"TF-IDF обучен на train+test: test {mf1(te.intent, clf.predict(vec_all.transform(te.text))):.3f} "
          f"(словарь и IDF «видели» тест; внутри Pipeline так не бывает)")

    # ------------------------------------------------------------ 3. подбор гиперпараметров
    print("\n== 3. Подбор гиперпараметров (GroupKFold(5) на train, метрика macro-F1) ==")
    grid = {"clf__alpha": [0.03, 0.1, 0.3, 1.0], "features__char__ngram_range": [(2, 4), (2, 5), (3, 6)],
            "features__word__min_df": [1, 2]}
    cv = GroupKFold(5)
    searches = {
        "GridSearchCV": GridSearchCV(make_intent_pipeline(), grid, scoring=F1, cv=cv, n_jobs=-1),
        "RandomizedSearchCV": RandomizedSearchCV(
            make_intent_pipeline(), {"clf__alpha": loguniform(0.01, 3.0), "features__char__ngram_range": [(2, 4), (2, 5), (3, 6)],
                                     "features__word__min_df": [1, 2]},
            n_iter=8, scoring=F1, cv=cv, n_jobs=-1, random_state=17),
        "HalvingGridSearchCV": HalvingGridSearchCV(make_intent_pipeline(), grid, scoring=F1, cv=cv, n_jobs=-1,
                                                   factor=3, random_state=17),
    }
    results = {}
    for name, s in searches.items():
        t = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s.fit(tr.text, tr.intent, groups=tr.group)
        if hasattr(s, "n_candidates_"):
            fits = f"{'→'.join(map(str, s.n_candidates_))} кандидатов на {'→'.join(map(str, s.n_resources_))} строк"
        else:
            fits = f"{len(s.cv_results_['params'])} кандидатов на {len(tr)} строк"
        results[name] = s
        print(f"{name:<20} {time.perf_counter() - t:5.1f} с, {fits}, ×{cv.get_n_splits()} фолдов")
        print(f"{'':<20} лучший CV {s.best_score_:.3f}, val {mf1(va.intent, s.predict(va.text)):.3f}, "
              f"{ {k.split('__')[-1]: (round(float(v), 3) if isinstance(v, float) else v) for k, v in s.best_params_.items()} }")
    best = results["GridSearchCV"]

    # ------------------------------------------------------------ 4. финал: train+val → test один раз
    print("\n== 4. Финальная модель: обучаем на train+val, оцениваем на test ОДИН раз ==")
    final = make_intent_pipeline().set_params(**best.best_params_)
    trva = pd.concat([tr, va])
    final.fit(trva.text, trva.intent)
    pred = final.predict(te.text)
    print(classification_report(te.intent, pred, digits=3, zero_division=0))
    for src in ("hand", "corpus"):
        m = te.source == src
        print(f"  {src:<7} n={m.sum():>3}  accuracy {(te.intent[m] == pred[m]).mean():.3f}  "
              f"macro-F1 {mf1(te.intent[m], pred[m]):.3f}  классов {te.intent[m].nunique()}")
    print("\nматрица ошибок (строки — истина):")
    print_cm(te.intent, pred)

    print("\nразбор ошибок (по одной на пару классов):")
    err = te.assign(pred=pred)[te.intent != pred]
    for (y, p), grp in err.groupby(["intent", "pred"]):
        print(f"  {SHORT[y]:>6} → {SHORT[p]:<6} ×{len(grp)}: {grp.text.iloc[0][:90]}")

    # ------------------------------------------------------------ 5. несбалансированные классы
    print("\n== 5. Несбалансированные классы: оставим 6 % примеров estimate_request в train ==")
    rng_state = 17
    minority = "estimate_request"
    keep = tr[tr.intent != minority]
    few = tr[tr.intent == minority].sample(frac=0.06, random_state=rng_state)
    imb = pd.concat([keep, few])
    print(f"estimate_request: {len(few)} из {len(imb)} строк ({len(few) / len(imb):.1%})")
    over = pd.concat([keep, resample(few, n_samples=int(keep.intent.value_counts().median()), replace=True,
                                     random_state=rng_state)])
    variants = {"без весов": (imb, None), "class_weight=balanced": (imb, "balanced"),
                "oversampling ×N": (over, None)}
    k = INTENTS.index(minority)
    print(f"{'вариант':<24}{'macro-F1':>9}{'recall(estim)':>15}{'prec(estim)':>13}{'PR-AUC(estim)':>15}")
    for name, (data, cw) in variants.items():
        m = make_intent_pipeline(class_weight=cw).fit(data.text, data.intent)
        p = m.predict(te.text)
        proba = m.predict_proba(te.text)[:, list(m.classes_).index(minority)]
        y_bin = (te.intent == minority).to_numpy()
        rec = ((p == minority) & y_bin).sum() / y_bin.sum()
        prec = ((p == minority) & y_bin).sum() / max(1, (p == minority).sum())
        print(f"{name:<24}{mf1(te.intent, p):>9.3f}{rec:>15.3f}{prec:>13.3f}{average_precision_score(y_bin, proba):>15.3f}")
    print(f"(доля класса в test = {(te.intent == minority).mean():.3f} — это PR-AUC случайного классификатора; k={k})")

    # ------------------------------------------------------------ 6. порог уверенности для маршрутизатора
    print("\n== 6. Маршрутизатор: порог уверенности → покрытие и точность (test) ==")
    proba = final.predict_proba(te.text)
    conf = proba.max(axis=1)
    top = np.array(final.classes_)[proba.argmax(axis=1)]
    print(f"{'порог':>6}{'покрытие':>10}{'accuracy':>10}{'в LLM':>8}")
    for thr in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7):
        m = conf >= thr
        print(f"{thr:>6.1f}{m.mean():>10.1%}{(top[m] == te.intent[m]).mean():>10.3f}{(~m).sum():>8}")

    # ------------------------------------------------------------ 7. сохранение
    print("\n== 7. Сохранение и скорость ==")
    joblib.dump(final, OUT / "intent_clf.joblib")
    router = IntentRouter(final, threshold=0.5)
    router.save(OUT / "intent_clf.skops")
    loaded = IntentRouter.load(OUT / "intent_clf.skops", threshold=0.5)
    same = (loaded.pipeline.predict(te.text) == pred).all()
    for p in (OUT / "intent_clf.joblib", OUT / "intent_clf.skops"):
        print(f"{p}: {p.stat().st_size / 1024:.0f} КБ")
    print(f"skops загружен, предсказания совпадают: {bool(same)}")
    one = te.text.iloc[0]
    loaded.route(one)
    t = time.perf_counter()
    for _ in range(200):
        loaded.route(one)
    t1 = (time.perf_counter() - t) / 200 * 1000
    t = time.perf_counter()
    loaded.route_many(te.text.tolist())
    tb = (time.perf_counter() - t) / len(te) * 1000
    print(f"один запрос: {t1:.2f} мс; пакет из {len(te)}: {tb:.3f} мс/запрос")
    for q in ("Сколько стоит однушка в Казани?", "Проверь фундамент 2×2 м, N = 1500 кН, суглинок",
              "Что входит в раздел АР?", "ну это самое, про дом"):
        print(f"  {q[:48]:<50} → {loaded.route(q)}")
    meta = {"best_params": {k: list(v) if isinstance(v, tuple) else v for k, v in best.best_params_.items()},
            "cv_group_f1": round(best.best_score_, 4), "test_macro_f1": round(mf1(te.intent, pred), 4),
            "test_accuracy": round(float((pred == te.intent).mean()), 4), "threshold": 0.5}
    (OUT / "intent_clf.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    # ------------------------------------------------------------ 8. тип документа по тексту пункта
    print("\n== 8. Классификатор типа документа (9 тем) по тексту пункта ==")
    cl = load_clauses_table()
    X = cl[["text", "n_chars", "n_numbers", "has_table", "has_formula"]]
    y = cl["topic"].astype(str)
    pre = ColumnTransformer([
        ("text", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2), "text"),
        ("num", Pipeline([("log", FunctionTransformer(np.log1p)), ("scale", StandardScaler())]), ["n_chars", "n_numbers"]),
        ("flags", "passthrough", ["has_table", "has_formula"]),
    ])
    doc_clf = Pipeline([("pre", pre), ("clf", LinearSVC(C=1.0, class_weight="balanced"))])
    cv5 = StratifiedKFold(5, shuffle=True, random_state=17)
    s_all = cross_val_score(doc_clf, X, y, cv=cv5, scoring=F1)
    s_txt = cross_val_score(Pipeline([("t", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)),
                                      ("clf", LinearSVC(class_weight="balanced"))]), cl["text"], y, cv=cv5, scoring=F1)
    print(f"CV(5) macro-F1: текст + числа {s_all.mean():.3f} ± {s_all.std():.3f}; только текст {s_txt.mean():.3f}")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=17)
    doc_clf.fit(Xtr, ytr)
    pd_ = doc_clf.predict(Xte)
    print(f"hold-out 25 % ({len(yte)} пунктов): macro-F1 {mf1(yte, pd_):.3f}, accuracy {(pd_ == yte).mean():.3f}")
    topics = sorted(y.unique())
    print_cm(yte, pd_, labels=topics)
    joblib.dump(doc_clf, OUT / "doctype_clf.joblib")
    print("сохранено:", OUT / "doctype_clf.joblib")


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    print(f"\nвсего {time.perf_counter() - t0:.0f} с")
