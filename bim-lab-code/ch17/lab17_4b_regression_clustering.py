# ch17/lab17_4b_regression_clustering.py
"""Лаба 17.4 (часть Б). Регрессия и кластеризация.

Регрессия: оцениваем сметную стоимость здания по его параметрам ДО запуска агентов. Данные генерируем сами:
1500 случайных зданий прогоняем через детерминированных агентов гл. 12 (архитектор → конструктор → сметчик) —
это «учитель». Модель учится повторять его за микросекунды: так можно мгновенно показать пользователю
порядок цены, пока считается полный проект. Здания, для которых расчёт фундамента не сходится, — тоже
данные (пропуски), их считаем отдельно.

Кластеризация: группируем 245 пунктов норм по смыслу без меток (TF-IDF + SVD и эмбеддинги e5) и сравниваем
кластеры с настоящими темами документов.

    python ch17/lab17_4b_regression_clustering.py
"""
from __future__ import annotations

import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import (adjusted_rand_score, mean_absolute_error, mean_absolute_percentage_error,
                             normalized_mutual_info_score, r2_score, silhouette_score)
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, Normalizer, OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.agents import ArchitectAgent, EstimatorAgent, StructuralAgent  # noqa: E402
from bimai.agents.sample import sample_spec  # noqa: E402
from bimai.ds import load_clauses_table  # noqa: E402
from bimai.nlp.site import CITY_TABLE  # noqa: E402
from bimai.schemas import BuildingType, Site, StructuralSystem  # noqa: E402

OUT = Path("runs/ch17")
# служебные слова норм: без них кластеры собираются вокруг «для», «при», «более», а не вокруг темы
RU_STOP = ("для при или более менее быть должна должен должно должны допускается принимается также если "
           "чем это как так все его она они них при этом которые который которая между после до над под "
           "без через только может могут следует таблица таблице пункта пункт см".split())


def generate_buildings(n: int = 1500, seed: int = 17) -> pd.DataFrame:
    r = random.Random(seed)
    rows = []
    for i in range(n):
        bt = r.choice(list(BuildingType))
        floors = {"private_house": (1, 3), "warehouse": (1, 2), "school": (2, 4)}.get(bt.value, (2, 16))
        req = dict(building_type=bt, floors=r.randint(*floors), length_m=float(r.choice(range(12, 73, 6))),
                   width_m=float(r.choice([9, 10.8, 12, 14, 15, 18, 21, 24])), floor_height_m=r.choice([2.8, 3.0, 3.3, 3.6]),
                   structural_system=r.choice(list(StructuralSystem)),
                   site=Site(city=r.choice(list(CITY_TABLE)), soil=r.choice(["sand", "sandy_loam", "loam", "clay"])))
        row = {"building_type": bt.value, "structural_system": req["structural_system"].value,
               "city": req["site"].city, "soil": req["site"].soil, "floors": req["floors"],
               "length_m": req["length_m"], "width_m": req["width_m"], "floor_height_m": req["floor_height_m"]}
        try:
            spec = sample_spec(**req)
            arch = ArchitectAgent().run(spec)
            struct = StructuralAgent().run(spec, arch)
            est = EstimatorAgent().run(spec, arch, struct)
            row |= {"total_mln": est.total_rub / 1e6, "direct_mln": est.direct_costs_rub / 1e6, "ok": True}
        except ValueError:                                     # ни один фундамент не прошёл проверку p ≤ R
            row |= {"total_mln": np.nan, "direct_mln": np.nan, "ok": False}
        rows.append(row)
    return pd.DataFrame(rows)


def regression() -> None:
    print("== Б1. Данные: 1500 зданий через агентов гл. 12 ==")
    t = time.perf_counter()
    df = generate_buildings()
    print(f"сгенерировано за {time.perf_counter() - t:.1f} с; расчёт не сошёлся у {(~df.ok).sum()} зданий "
          f"({(~df.ok).mean():.1%}) — их исключаем из обучения")
    print(df[~df.ok].groupby("soil").size().rename("не сошлось").to_dict(), "← по грунтам")
    df = df[df.ok].reset_index(drop=True)
    df["area_m2"] = df.length_m * df.width_m * df.floors            # признаки, придуманные инженером
    df["facade_m2"] = 2 * (df.length_m + df.width_m) * df.floors * df.floor_height_m
    print(df[["floors", "area_m2", "total_mln"]].describe().round(1).T.to_string())
    df.to_parquet(OUT / "buildings_cost.parquet", index=False)

    cat = ["building_type", "structural_system", "city", "soil"]
    raw_num = ["floors", "length_m", "width_m", "floor_height_m"]
    eng_num = raw_num + ["area_m2", "facade_m2"]
    tr, te = train_test_split(df, test_size=0.2, random_state=17)

    def ridge(num):
        pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat), ("num", StandardScaler(), num)])
        return Pipeline([("pre", pre), ("reg", Ridge(alpha=1.0))])

    def log_log(num):
        # стоимость ≈ c · площадь^b → log(стоимость) линейна по log(площади): логарифм и у цели, и у признаков
        pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat),
                                 ("num", make_pipeline(FunctionTransformer(np.log), StandardScaler()), num)])
        return TransformedTargetRegressor(regressor=Pipeline([("pre", pre), ("reg", Ridge(alpha=1.0))]),
                                          func=np.log, inverse_func=np.exp)

    hgb_pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
                                 ("num", "passthrough", eng_num)])
    models = {
        "Ridge, сырые признаки": (ridge(raw_num), raw_num),
        "Ridge + площадь, фасад": (ridge(eng_num), eng_num),
        "Ridge log-log + признаки": (log_log(eng_num), eng_num),
        "RandomForest": (Pipeline([("pre", hgb_pre), ("reg", RandomForestRegressor(300, n_jobs=-1, random_state=17))]), eng_num),
        "HistGradientBoosting": (Pipeline([("pre", hgb_pre), ("reg", HistGradientBoostingRegressor(random_state=17))]), eng_num),
    }
    print(f"\n== Б2. Модели (train {len(tr)}, test {len(te)}) ==")
    print(f"{'модель':<28}{'MAE, млн ₽':>11}{'MAPE':>8}{'R² test':>9}{'R² CV(5)':>10}")
    for name, (m, num) in models.items():
        X = cat + num
        m.fit(tr[X], tr.total_mln)
        p = m.predict(te[X])
        cv = cross_val_score(m, tr[X], tr.total_mln, cv=KFold(5, shuffle=True, random_state=17), scoring="r2")
        print(f"{name:<28}{mean_absolute_error(te.total_mln, p):>11.2f}{mean_absolute_percentage_error(te.total_mln, p):>8.1%}"
              f"{r2_score(te.total_mln, p):>9.3f}{cv.mean():>10.3f}")

    print("\n== Б3. Утечка целевой переменной: признак, которого не будет при прогнозе ==")
    leak = ridge(eng_num + ["direct_mln"])
    leak.fit(tr[cat + eng_num + ["direct_mln"]], tr.total_mln)
    p = leak.predict(te[cat + eng_num + ["direct_mln"]])
    print(f"+ direct_mln (прямые затраты из той же сметы): R² {r2_score(te.total_mln, p):.4f}, "
          f"MAPE {mean_absolute_percentage_error(te.total_mln, p):.2%} — «слишком хорошо»: прямые затраты известны "
          f"только ПОСЛЕ сметы, т. е. признак содержит ответ")


def clustering() -> None:
    print("\n== Б4. Кластеризация пунктов норм ==")
    cl = load_clauses_table()
    y = cl["topic"].astype(str).to_numpy()
    tfidf = TfidfVectorizer(sublinear_tf=True, min_df=2, token_pattern=r"(?u)\b[^\W\d_]{3,}\b", stop_words=RU_STOP)
    X = tfidf.fit_transform(cl["text"])
    lsa = make_pipeline(TruncatedSVD(100, random_state=17), Normalizer(copy=False))
    Z = lsa.fit_transform(X)
    print(f"TF-IDF {X.shape} → LSA {Z.shape}")
    print(f"{'k':>3}{'silhouette':>12}{'ARI':>7}{'NMI':>7}")
    for k in (5, 7, 9, 11, 13):
        lab = KMeans(k, n_init=10, random_state=17).fit_predict(Z)
        print(f"{k:>3}{silhouette_score(Z, lab):>12.3f}{adjusted_rand_score(y, lab):>7.3f}"
              f"{normalized_mutual_info_score(y, lab):>7.3f}")
    km = KMeans(9, n_init=10, random_state=17).fit(Z)
    terms = np.array(tfidf.get_feature_names_out())
    centers = lsa.named_steps["truncatedsvd"].inverse_transform(km.cluster_centers_)
    print("\nk = 9: ключевые слова кластера и преобладающая тема:")
    for c in range(9):
        m = km.labels_ == c
        top_topic = pd.Series(y[m]).value_counts()
        print(f"  {c}: n={m.sum():>3} {top_topic.index[0]:<13} ({top_topic.iloc[0] / m.sum():.0%})  "
              f"{', '.join(terms[np.argsort(-centers[c])[:5]])}")
    e5_path = OUT / "clause_e5.npy"
    if e5_path.exists():
        E = np.load(e5_path)
        lab = KMeans(9, n_init=10, random_state=17).fit_predict(E)
        print(f"\nэмбеддинги e5 (из лабы 17.2), k = 9: ARI {adjusted_rand_score(y, lab):.3f}, "
              f"NMI {normalized_mutual_info_score(y, lab):.3f}, silhouette {silhouette_score(E, lab, metric='cosine'):.3f}")
    else:
        print("\n(нет runs/ch17/clause_e5.npy — запустите лабу 17.2, чтобы сравнить с эмбеддингами e5)")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    regression()
    clustering()
    print(f"\nвсего {time.perf_counter() - t0:.0f} с")
