# ch17/lab17_3_pandas.py
"""Лаба 17.3. Pandas: таблица пунктов норм, грязные данные, журнал запросов сервисов, оптимизация памяти.

Часть A — clauses.parquet (245 пунктов): groupby, merge с эталоном вопросов, очистка «грязного» CSV.
Часть B — СИНТЕТИЧЕСКИЙ журнал запросов сервисов гл. 14 (gateway, parser, retrieval, design): 1 млн строк
за 7 дней, суточный профиль, пропуски, инцидент 4 декабря 14:00–15:30 у retrieval. Журнал генерируется
этим скриптом (seed = 17) — настоящих логов в курсе нет. Форматы CSV/JSON/Parquet, чтение кусками,
категории и pyarrow, временные ряды, поиск инцидента.

    python ch17/lab17_3_pandas.py            # ~40 с, пишет runs/ch17/logs/*
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai import GOLDEN_DIR  # noqa: E402
from bimai.ds import INTENTS, load_clauses_table  # noqa: E402
from bimai.ds.templates import CITIES  # noqa: E402

OUT = Path("runs/ch17/logs")
N_ROWS = 1_000_000


def mb(x: float) -> str:
    return f"{x / 2**20:7.1f} МиБ"


def mem(df: pd.DataFrame) -> int:
    return int(df.memory_usage(deep=True).sum())


def tick() -> float:
    return time.perf_counter()


# ---------------------------------------------------------------- часть A


def part_a() -> None:
    print("== A1. clauses.parquet: обзор и groupby ==")
    df = load_clauses_table()
    print(df.dtypes.to_string())
    agg = (df.groupby("topic", observed=True)
             .agg(clauses=("clause_id", "size"), chars_mean=("n_chars", "mean"), numbers_mean=("n_numbers", "mean"),
                  tables=("has_table", "sum"), formulas=("has_formula", "sum"))
             .sort_values("numbers_mean", ascending=False).round(1))
    print(agg.to_string())

    print("\n== A2. merge: какие пункты спрашивают в эталоне retrieval_qa ==")
    qa = pd.read_json(GOLDEN_DIR / "retrieval_qa.jsonl", lines=True)
    gold = qa.explode("gold")                                    # список эталонных пунктов → строки
    gold = pd.json_normalize(gold["gold"].tolist()).assign(qid=gold["id"].values)
    asked = gold.groupby(["doc_id", "clause_id"]).size().rename("n_questions").reset_index()
    m = df.merge(asked, on=["doc_id", "clause_id"], how="left", validate="one_to_one", indicator=True)
    m["n_questions"] = m["n_questions"].fillna(0).astype("uint8")
    print(m["_merge"].value_counts().to_string())
    cov = m.groupby("topic", observed=True)["n_questions"].agg(asked_clauses=lambda s: int((s > 0).sum()),
                                                                questions="sum")
    print(cov.T.to_string())
    print("пункты с таблицами спрашивают чаще:",
          m.groupby("has_table")["n_questions"].mean().round(2).to_dict())

    print("\n== A3. Очистка грязного CSV ==")
    rng = np.random.default_rng(17)
    dirty = df[["doc_id", "clause_id", "topic", "n_chars", "n_numbers"]].astype(str).copy()
    idx = rng.choice(len(dirty), 30, replace=False)
    dirty.loc[idx[:10], "n_chars"] = ""                          # пропуски
    dirty.loc[idx[10:15], "n_numbers"] = "н/д"                   # мусор вместо числа
    dirty.loc[idx[15:25], "doc_id"] = "  " + dirty.loc[idx[15:25], "doc_id"].str.lower() + " "
    dirty = pd.concat([dirty, dirty.iloc[:7]], ignore_index=True)    # дубли
    p = OUT / "clauses_dirty.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    dirty.to_csv(p, index=False)

    raw = pd.read_csv(p, dtype=str, keep_default_na=False)
    print(f"сырой: {raw.shape}, dtypes={raw.dtypes.unique().tolist()}")
    clean = (raw
             .assign(doc_id=lambda d: d["doc_id"].str.strip().str.upper(),
                     n_chars=lambda d: pd.to_numeric(d["n_chars"].replace("", np.nan), errors="coerce"),
                     n_numbers=lambda d: pd.to_numeric(d["n_numbers"], errors="coerce"))
             .drop_duplicates(subset=["doc_id", "clause_id"]))
    print("пропуски после разбора:", clean.isna().sum()[lambda s: s > 0].to_dict())
    clean["n_chars"] = clean.groupby("topic")["n_chars"].transform(lambda s: s.fillna(s.median()))
    clean["n_numbers"] = clean["n_numbers"].fillna(0)
    clean = clean.astype({"n_chars": "uint16", "n_numbers": "uint8", "doc_id": "category", "topic": "category"})
    print(f"чистый: {clean.shape}, уникальных doc_id: {sorted(clean['doc_id'].unique())[:3]}…, "
          f"пропусков: {int(clean.isna().sum().sum())}")


# ---------------------------------------------------------------- часть B: синтетический журнал


SERVICES = {   # сервис: (доля строк, эндпоинт, медиана задержки мс, σ логнормального)
    "gateway": (0.40, "/v1/run", 1100.0, 0.45),
    "parser": (0.25, "/parse", 15.0, 0.35),
    "retrieval": (0.25, "/search", 40.0, 0.40),
    "design": (0.10, "/design", 900.0, 0.50),
}
INCIDENT = (pd.Timestamp("2026-12-04 14:00"), pd.Timestamp("2026-12-04 15:30"))


def make_log(n: int = N_ROWS, seed: int = 17) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hours = np.arange(7 * 24)
    diurnal = 0.15 + np.clip(np.sin((hours % 24 - 7) / 14 * np.pi), 0, None)    # ночью мало, днём пик
    diurnal[(hours // 24) >= 5] *= 0.4                                         # выходные
    h = rng.choice(hours, size=n, p=diurnal / diurnal.sum())
    ts = pd.Timestamp("2026-12-01") + pd.to_timedelta(h * 3600 + rng.uniform(0, 3600, n), unit="s")
    names = list(SERVICES)
    svc = rng.choice(len(names), size=n, p=[SERVICES[s][0] for s in names])
    med = np.array([SERVICES[s][2] for s in names])[svc]
    sig = np.array([SERVICES[s][3] for s in names])[svc]
    lat = med * np.exp(rng.standard_normal(n) * sig)
    intent = rng.choice(INTENTS, size=n, p=[0.30, 0.25, 0.15, 0.12, 0.10, 0.08])
    # вне темы шлюз отвечает отказом сразу, без поиска и LLM (фильтр гл. 15) — это ~3 % обычной задержки
    lat[(svc == names.index("gateway")) & (intent == "out_of_scope")] *= 0.03
    status = rng.choice([200, 400, 422, 500, 503], size=n, p=[0.972, 0.012, 0.008, 0.005, 0.003])
    inc = (ts >= INCIDENT[0]) & (ts < INCIDENT[1]) & (svc == names.index("retrieval"))
    lat[inc] *= 5
    status[inc] = np.where(rng.random(inc.sum()) < 0.08, 503, status[inc])
    lat[status == 503] = np.nan                                                 # таймаут: задержки нет
    city_names = list(CITIES)
    city = np.array(city_names, dtype=object)[rng.integers(0, len(city_names), n)]
    city[rng.random(n) < 0.15] = None                                           # город не указан
    df = pd.DataFrame({
        "ts": ts, "service": np.array(names)[svc], "endpoint": np.array([SERVICES[s][1] for s in names])[svc],
        "status": status, "latency_ms": lat.round(1), "intent": intent, "city": city,
        "trace_id": [f"{x:016x}" for x in rng.integers(0, 2**63, n)],
        "tokens_out": np.where(svc == names.index("design"), rng.integers(200, 2000, n), 0),
    }).sort_values("ts", kind="stable", ignore_index=True)
    return df


def part_b() -> None:
    print(f"\n== B1. Генерация синтетического журнала ({N_ROWS:,} строк) ==".replace(",", " "))
    t = tick()
    log = make_log()
    print(f"готово за {tick() - t:.1f} с; период {log['ts'].min()} … {log['ts'].max()}")
    print(log.head(3).to_string())

    print("\n== B2. Форматы: CSV, JSON Lines, Parquet ==")
    csv, jsl, pq = OUT / "service_log.csv", OUT / "service_log.jsonl", OUT / "service_log.parquet"
    rows = []
    t = tick(); log.to_csv(csv, index=False); w_csv = tick() - t
    t = tick(); log.iloc[:200_000].to_json(jsl, orient="records", lines=True, date_format="iso"); w_js = tick() - t
    t = tick(); log.to_parquet(pq, index=False, compression="zstd"); w_pq = tick() - t
    t = tick(); a = pd.read_csv(csv); r_csv = tick() - t
    t = tick(); pd.read_csv(csv, parse_dates=["ts"]); r_csv_dt = tick() - t
    t = tick(); pd.read_csv(csv, engine="pyarrow"); r_csv_pa = tick() - t
    t = tick(); pd.read_json(jsl, lines=True); r_js = tick() - t
    t = tick(); b = pd.read_parquet(pq); r_pq = tick() - t
    t = tick(); pd.read_parquet(pq, columns=["service", "latency_ms"]); r_pq_cols = tick() - t
    rows += [("CSV", csv.stat().st_size, w_csv, r_csv), ("CSV + parse_dates", csv.stat().st_size, w_csv, r_csv_dt),
             ("CSV, engine=pyarrow", csv.stat().st_size, w_csv, r_csv_pa),
             ("JSON Lines (200k строк)", jsl.stat().st_size, w_js, r_js), ("Parquet zstd", pq.stat().st_size, w_pq, r_pq),
             ("Parquet, 2 колонки", pq.stat().st_size, w_pq, r_pq_cols)]
    print(f"{'формат':<24}{'размер':>12}{'запись, с':>11}{'чтение, с':>11}")
    for name, size, w, r in rows:
        print(f"{name:<24}{mb(size):>12}{w:>11.2f}{r:>11.2f}")
    print(f"типы после CSV: ts={a['ts'].dtype}, city={a['city'].dtype}; после Parquet: ts={b['ts'].dtype}, "
          f"city={b['city'].dtype} — Parquet хранит схему, CSV — нет")

    print("\n== B3. Память: object → str → category → downcast ==")
    as_obj = log.astype({c: object for c in ("service", "endpoint", "intent", "city", "trace_id")})
    opt = log.astype({"service": "category", "endpoint": "category", "intent": "category", "city": "category",
                      "status": "uint16", "latency_ms": "float32", "tokens_out": "uint16"})
    pa_df = pd.read_parquet(pq, dtype_backend="pyarrow")
    print(f"object-строки          {mb(mem(as_obj))}")
    print(f"str (по умолчанию в pandas 3) {mb(mem(log))}")
    print(f"category + downcast    {mb(mem(opt))}")
    print(f"dtype_backend=pyarrow  {mb(mem(pa_df))}")
    per_col = pd.DataFrame({"object": as_obj.memory_usage(deep=True), "optimized": opt.memory_usage(deep=True)})
    print((per_col / 2**20).round(1).drop("Index").to_string())
    print("trace_id почти уникален (", log["trace_id"].nunique(), ") — категория ему не поможет; "
          "service (4 значения) сжимается в ~1 байт на строку")

    print("\n== B4. groupby: задержки и ошибки по сервисам ==")
    g = (opt.assign(is_error=opt["status"] >= 500)
            .groupby("service", observed=True)
            .agg(requests=("trace_id", "size"), err_rate=("is_error", "mean"),
                 p50=("latency_ms", "median"), p95=("latency_ms", lambda s: s.quantile(0.95)),
                 timeouts=("latency_ms", lambda s: int(s.isna().sum()))))
    g["err_rate"] = (g["err_rate"] * 100).round(2)
    g[["p50", "p95"]] = g[["p50", "p95"]].astype("float64").round(1)
    print(g.to_string())

    print("\n== B5. Чтение кусками (chunksize) и почему p95 так не посчитать точно ==")
    bins = np.concatenate([[0], np.geomspace(1, 60_000, 200)])                  # гистограмма, как у Prometheus
    tot, hist = None, {}
    t = tick()
    for chunk in pd.read_csv(csv, chunksize=250_000, usecols=["service", "status", "latency_ms"],
                             dtype={"service": "category", "status": "uint16", "latency_ms": "float32"}):
        part = chunk.groupby("service", observed=True).agg(n=("status", "size"), err=("status", lambda s: (s >= 500).sum()))
        tot = part if tot is None else tot.add(part, fill_value=0)
        for svc_name, s in chunk.groupby("service", observed=True)["latency_ms"]:
            hist[svc_name] = hist.get(svc_name, 0) + np.histogram(s.dropna(), bins=bins)[0]
    t_chunks = tick() - t
    approx = {}
    for svc_name, hcount in hist.items():
        cdf = np.cumsum(hcount) / hcount.sum()
        approx[svc_name] = bins[1:][np.searchsorted(cdf, 0.95)]
    cmp = pd.DataFrame({"n_chunks": tot["n"].astype(int), "n_full": g["requests"],
                        "p95_hist": pd.Series(approx).round(0), "p95_exact": g["p95"].round(0)})
    print(cmp.to_string())
    print(f"4 куска по 250k за {t_chunks:.1f} с; суммы и счётчики складываются точно, квантили — только приближённо "
          f"(через гистограмму, как histogram_quantile в гл. 15)")

    print("\n== B6. Временной ряд: retrieval по 5 минут, поиск инцидента ==")
    r = opt[opt["service"] == "retrieval"].set_index("ts")
    ts5 = r.resample("5min").agg({"latency_ms": lambda s: s.quantile(0.95), "status": lambda s: (s >= 500).mean()})
    ts5.columns = ["p95_ms", "err_rate"]
    ts5["count"] = r["trace_id"].resample("5min").size()
    ts5["baseline"] = ts5["p95_ms"].rolling("6h", min_periods=12).median().shift(1)
    alert = ts5[(ts5["p95_ms"] > 3 * ts5["baseline"]) & (ts5["count"] >= 20)]
    print(f"окон по 5 минут: {len(ts5)}; тревожных: {len(alert)}; "
          f"с {alert.index.min()} по {alert.index.max() + pd.Timedelta('5min')}")
    print(alert.head(4).round(3).to_string())
    daily = opt.set_index("ts").resample("D").agg({"trace_id": "size", "tokens_out": "sum"})
    daily.columns = ["requests", "llm_tokens_out"]
    print(daily.to_string())
    hourly = opt.groupby(opt["ts"].dt.hour)["trace_id"].size()
    print("пик нагрузки по часам:", hourly.idxmax(), "ч; минимум:", hourly.idxmin(), "ч")

    print("\n== B7. merge: каталог намерений и SLA ==")
    catalog = pd.DataFrame({"intent": list(INTENTS),
                            "handler": ["retrieval", "design", "design", "design", "retrieval", "gateway"],
                            "sla_ms": [2000, 3000, 3000, 3000, 2000, 300]})
    gw = opt[opt["service"] == "gateway"]
    j = gw.merge(catalog, on="intent", how="left", validate="many_to_one")
    sla = (j.assign(breach=j["latency_ms"] > j["sla_ms"])
             .groupby(["intent", "handler"], observed=True)
             .agg(requests=("trace_id", "size"), breach_rate=("breach", "mean"))
             .sort_values("breach_rate", ascending=False))
    sla["breach_rate"] = (sla["breach_rate"] * 100).round(1)
    print(sla.to_string())
    by_city = (opt.assign(city=opt["city"].cat.add_categories("не указан").fillna("не указан"))
                  .groupby("city", observed=True).size().sort_values(ascending=False).head(5))
    print("топ-5 городов (пропуски заполнены явно):", by_city.to_dict())

    stats = {"rows": len(log), "mem_object_mib": round(mem(as_obj) / 2**20, 1), "mem_str_mib": round(mem(log) / 2**20, 1),
             "mem_optimized_mib": round(mem(opt) / 2**20, 1), "incident_windows": int(len(alert))}
    (OUT / "summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nсводка:", stats)


if __name__ == "__main__":
    t0 = tick()
    part_a()
    part_b()
    print(f"\nвсего {tick() - t0:.0f} с")
