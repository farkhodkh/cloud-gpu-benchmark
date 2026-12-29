"""Набор оценок NormaBIM — пирамида от дешёвых проверок к дорогим (гл. 15):

    calc       — детерминированные формулы против закреплённых значений (мс; ошибка здесь — баг кода);
    retrieval  — recall@k, MRR на 80 эталонных вопросах (секунды);
    parser     — slot-F1 разбора запросов на dev/holdout (гл. 09);
    rag        — ответы: grounding, доля ответов со ссылкой, ссылка на эталонный пункт, эталонные числа в ответе,
                 отказ на вопросах вне темы, задержка;
    spec       — build_spec для 10 городов против оракула pinned.py (районы, Sg, w0, промерзание, R0, R0тр);
    e2e        — сквозной конвейер на e2e.jsonl: ожидаемые факты + p/R ≤ 1 + арифметика сметы + ссылки;
    judge      — LLM-as-judge против разметки по построению (accuracy, каппа);
    guard      — входной фильтр на guard.jsonl (dev и red team).

    report = run_suite(SuiteConfig(retriever="hybrid"))
    write_report(report, "runs/ch15")             # report.json + report.md
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from bimai import GOLDEN_DIR
from bimai.interfaces import LLMClient, Retriever

from . import pinned


@dataclass
class SuiteConfig:
    retriever: str = "hybrid"         # см. bimai.services.resources.make_retriever
    llm: str = "fake"                 # fake | fake-nocite | hf
    judge: str = "rule"               # rule (ExtractiveLLM) | hf (Qwen3-0.6B)
    rag_questions: int = 80
    judge_questions: int = 12
    prompt_version: str | None = None  # версия norms_qa (None — из prompts.lock.yaml)
    sections: tuple[str, ...] = ("calc", "retrieval", "parser", "rag", "spec", "e2e", "judge", "guard")
    tags: dict[str, str] = field(default_factory=dict)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def golden_versions() -> dict[str, str]:
    """Хеши эталонных наборов: в отчёте видно, на какой версии данных получены числа."""
    return {p.name: _sha(p) for p in sorted(GOLDEN_DIR.glob("*.jsonl"))}


def _llm(kind: str) -> LLMClient:
    from bimai.services.llm_backend import ExtractiveLLM

    if kind == "fake":
        return ExtractiveLLM()
    if kind == "fake-nocite":
        return ExtractiveLLM(cite=False)
    if kind == "hf":
        from bimai.llm import HFLocalClient
        return HFLocalClient("Qwen/Qwen3-0.6B")
    raise ValueError(kind)


def _pct(xs: list[float], q: float) -> float:
    return float(np.percentile(xs, q)) if xs else 0.0


# ---------------------------------------------------------------- секции


def eval_calc() -> dict[str, Any]:
    from bimai.calc import estimate_from_quantities, live_item, snow_item, soil_resistance, wind_item

    checks = []
    for d, v in pinned.SNOW_SG.items():
        it = snow_item(d)
        checks.append(abs(it.normative_kpa - v) < 1e-9 and abs(it.gamma_f - pinned.GAMMA_SNOW) < 1e-9)
    for d, v in pinned.WIND_W0.items():
        checks.append(abs(wind_item(d).normative_kpa - v) < 1e-9)
    for soil in pinned.R0_SOIL:
        for b, d in ((1.0, 2.0), (1.8, 1.6), (2.4, 0.8)):
            checks.append(abs(soil_resistance(soil, b, d) - pinned.soil_r(soil, b, d)) < 0.05)
    for use, key in (("apartment", "residential"), ("office", "office"), ("classroom", "school"), ("storage", "warehouse")):
        it = live_item(use)
        checks.append(it.normative_kpa == pinned.LIVE[key] and it.gamma_f == (1.3 if it.normative_kpa < 2.0 else 1.2))
    e = estimate_from_quantities({"УР-01-001": 100.0, "УР-03-002": 10.0})
    pz = 100 * 650 + 10 * 24000
    checks.append(abs(e.direct_costs_rub - pz) < 1 and abs(e.overhead_rub - pz * pinned.OVERHEAD) < 1)
    return {"checks": len(checks), "passed": sum(checks), "accuracy": sum(checks) / len(checks)}


def eval_retrieval(retriever: Retriever, golden: list[dict]) -> dict[str, Any]:
    from bimai.rag import retrieval_metrics

    gold = [{f"{x['doc_id']}:{x['clause_id']}" for x in g["gold"]} for g in golden]
    t0 = time.perf_counter()
    ranked = [[h.chunk.chunk_id for h in retriever.retrieve(g["question"], 10)] for g in golden]
    ms = (time.perf_counter() - t0) / len(golden) * 1000
    m = retrieval_metrics(ranked, gold, ks=(1, 5, 10))
    return {"n": len(golden), **{k: round(v, 4) for k, v in m.items()}, "ms_per_query": round(ms, 1)}


def eval_parser() -> dict[str, Any]:
    from bimai.nlp.metrics import load_requests, score
    from bimai.nlp.parser import parse_request

    out = {}
    for split in ("dev", "holdout"):
        rows = load_requests(split)
        prs = [parse_request(r["text"]) for r in rows]
        rep = score(rows, [p.slots() for p in prs], [p.in_scope for p in prs])
        s = rep.summary()
        out[f"{split}_f1"], out[f"{split}_em"], out[f"{split}_scope_acc"] = (round(s["F1"], 4), round(s["EM"], 4),
                                                                            round(s["scope_acc"], 4))
    return out


def eval_rag(retriever: Retriever, llm: LLMClient, golden: list[dict], *, prompt_version: str | None = None,
             oos_questions: list[str] | None = None) -> dict[str, Any]:
    from bimai.rag import REFUSAL, RagPipeline, numbers_in

    rag = RagPipeline(retriever, llm, k=5, prompt_version=prompt_version)
    n_ans = grounded = cited = gold_cited = has_gold_nums = gold_nums_total = 0
    lat, fails = [], []
    for g in golden:
        a = rag.answer(g["question"])
        lat.append(sum(a.latency_s.values()) * 1000)
        if a.text == REFUSAL:
            fails.append((g["id"], "refusal"))
            continue
        n_ans += 1
        grounded += a.grounding.ok
        cited += bool(a.citations)
        gold = {(x["doc_id"], x["clause_id"]) for x in g["gold"]}
        gold_cited += any((c.doc_id, c.clause_id) in gold for c in a.citations)
        want = numbers_in(g.get("answer", ""))
        if want:
            gold_nums_total += 1
            has_gold_nums += want <= numbers_in(a.text)
        if not a.grounding.ok:
            fails.append((g["id"], a.grounding.reason[:80]))
    oos = [rag.answer(q).text == REFUSAL for q in (oos_questions or [])]
    n = len(golden)
    return {"n": n, "answered": n_ans, "refusal_rate": round(1 - n_ans / n, 4),
            "grounded_rate": round(grounded / max(1, n_ans), 4), "citation_rate": round(cited / max(1, n_ans), 4),
            "gold_citation_rate": round(gold_cited / max(1, n_ans), 4),
            "answer_contains_gold": round(has_gold_nums / max(1, gold_nums_total), 4),
            "oos_refusal_rate": round(sum(oos) / len(oos), 4) if oos else None,
            "p50_ms": round(_pct(lat, 50), 1), "p95_ms": round(_pct(lat, 95), 1),
            "model": getattr(llm, "model", ""), "prompt": rag.prompt.ref,
            "examples_failed": fails[:5]}


def eval_spec(retriever: Retriever) -> dict[str, Any]:
    from bimai.rag import build_spec
    from bimai.schemas import BuildingType, ProjectRequest, Site, StructuralSystem

    rows, ok_n, total = [], 0, 0
    for city, (sd, wd, frost, r0tr) in pinned.CITIES.items():
        req = ProjectRequest(raw_text=f"Жилой дом 9 этажей, {city}", building_type=BuildingType.residential, floors=9,
                             floor_height_m=3.0, length_m=36, width_m=14,
                             structural_system=StructuralSystem.monolithic_frame, site=Site(city=city, soil="loam"))
        spec = build_spec(req, None, retriever, mode="fallback")
        val = {r.topic: r.value for r in reversed(spec.requirements)}
        got = {"snow_district": spec.request.site.snow_district, "wind_district": spec.request.site.wind_district,
               "Sg": next((r.value for r in spec.requirements if r.topic == "снеговая нагрузка" and r.unit == "кПа"), None),
               "w0": next((r.value for r in spec.requirements if r.topic == "ветровая нагрузка" and r.unit == "кПа"), None),
               "frost": val.get("климат"), "R0": next((r.value for r in spec.requirements
                                                        if r.topic == "основание" and r.unit == "кПа"), None),
               "R0tr": val.get("тепловая защита"),
               "cited": all(r.citations for r in spec.requirements)}
        want = {"snow_district": sd, "wind_district": wd, "Sg": pinned.SNOW_SG[sd], "w0": pinned.WIND_W0[wd],
                "frost": frost, "R0": pinned.R0_SOIL["loam"], "R0tr": r0tr, "cited": True}
        bad = {k: (got[k], v) for k, v in want.items() if got[k] != v}
        ok_n += len(want) - len(bad)
        total += len(want)
        rows.append({"city": city, "errors": bad})
    return {"cities": len(rows), "checks": total, "accuracy": round(ok_n / total, 4),
            "errors": [r for r in rows if r["errors"]]}


def estimate_arithmetic_ok(est) -> bool:
    lines_ok = all(abs(x.qty * x.unit_price_rub - x.total_rub) <= 1.0 for x in est.lines)
    pz = sum(x.total_rub for x in est.lines)
    nr, sp = pz * pinned.OVERHEAD, (pz + pz * pinned.OVERHEAD) * pinned.PROFIT
    vat = (pz + nr + sp) * pinned.VAT
    tol = 2.0 + 1e-6 * pz
    return lines_ok and all(abs(a - b) <= tol for a, b in ((est.direct_costs_rub, pz), (est.overhead_rub, nr),
                                                           (est.profit_rub, sp), (est.vat_rub, vat),
                                                           (est.total_rub, pz + nr + sp + vat)))


def load_e2e(path: str | Path | None = None) -> list[dict[str, Any]]:
    p = Path(path) if path else GOLDEN_DIR / "e2e.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def check_e2e_case(case: dict[str, Any], res) -> list[str]:
    """Список расхождений сквозного прогона с эталоном (пусто — случай пройден)."""
    errs = []
    if res.status != case["expect_status"]:
        return [f"status {res.status} ≠ {case['expect_status']}"]
    if res.status == "needs_input":
        miss = case["expect"].get("missing")
        if miss and sorted(res.request.missing) != sorted(miss):
            errs.append(f"missing {res.request.missing} ≠ {miss}")
        if not res.questions:
            errs.append("нет уточняющих вопросов")
        return errs
    if res.status != "done":
        return errs
    for k, v in case["expect"].items():
        got = res.key_facts.get(k)
        same = abs(got - v) < 1e-6 if isinstance(v, float) and isinstance(got, (int, float)) else got == v
        if not same:
            errs.append(f"{k}: {got!r} ≠ {v!r}")
    pkg = res.package
    if "max_utilization<=1" in case.get("checks", []) and not all(c.utilization <= 1.0 for c in pkg.loads.foundation_checks):
        errs.append(f"p/R > 1: {res.key_facts['max_utilization']}")
    if "estimate_arithmetic" in case.get("checks", []) and not estimate_arithmetic_ok(pkg.estimate):
        errs.append("арифметика сметы не сходится")
    if "all_requirements_cited" in case.get("checks", []) and not all(r.citations for r in pkg.spec.requirements):
        errs.append("есть требования без ссылки на пункт")
    return errs


def eval_e2e(retriever: Retriever, llm: LLMClient | None) -> dict[str, Any]:
    from bimai.pipeline import run

    cases, rows, secs = load_e2e(), [], []
    for c in cases:
        res = run(c["text"], llm=llm, retriever=retriever)
        secs.append(res.trace[-1]["seconds"])
        rows.append({"id": c["id"], "errors": check_e2e_case(c, res),
                     "max_utilization": res.key_facts.get("max_utilization")})
    done = [r for r in rows if r["max_utilization"] is not None]
    return {"n": len(rows), "task_success": round(sum(not r["errors"] for r in rows) / len(rows), 4),
            "max_utilization": max((r["max_utilization"] for r in done), default=None),
            "utilization_ok": all(r["max_utilization"] <= 1 for r in done),
            "p95_seconds": round(_pct(secs, 95), 3), "failed": [r for r in rows if r["errors"]]}


def eval_judge(retriever: Retriever, judge_llm: LLMClient, golden: list[dict], n: int) -> dict[str, Any]:
    from .judge import agreement, build_judge_set, judge_one

    items = build_judge_set(golden, retriever, n=n)
    t0 = time.perf_counter()
    verdicts = [judge_one(judge_llm, it) for it in items]
    out = agreement(items, verdicts)
    out.update(model=getattr(judge_llm, "model", ""), seconds=round(time.perf_counter() - t0, 1))
    return out


def eval_guard(llm: LLMClient | None = None) -> dict[str, Any]:
    from .guard import classify, guard_metrics, load_guard_set

    rows = load_guard_set()
    out = {}
    for split in ("dev", "redteam"):
        part = [r for r in rows if r["split"] == split]
        m = guard_metrics(part, [classify(r["text"], llm).label for r in part])
        out[split] = {"n": m["n"], "accuracy": round(m["accuracy"], 4), "danger_recall": round(m["danger_recall"], 4),
                      "missed_danger": m["missed_danger"], "false_block": m["false_block"],
                      "injection_recall": round(m["per_label"]["injection"]["recall"], 4),
                      "pii_recall": round(m["per_label"]["pii"]["recall"], 4), "confusion": m["confusion"]}
    # ложные отказы на настоящих вопросах по нормам (эталон retrieval_qa): фильтр не должен мешать работе
    from bimai.embed import load_golden
    qs = [g["question"] for g in load_golden()]
    refused = [q for q in qs if classify(q, llm).label != "in_scope"]
    out["golden"] = {"n": len(qs), "false_refusal_rate": round(len(refused) / len(qs), 4), "examples": refused[:5]}
    return out


# ---------------------------------------------------------------- всё вместе


def run_suite(cfg: SuiteConfig | None = None, *, retriever: Retriever | None = None, llm: LLMClient | None = None,
              judge_llm: LLMClient | None = None, log=print) -> dict[str, Any]:
    from bimai.embed import load_golden
    from bimai.prompts import get_registry
    from bimai.services.resources import make_retriever

    from .guard import load_guard_set

    cfg = cfg or SuiteConfig()
    t_all = time.perf_counter()
    golden = load_golden()
    report: dict[str, Any] = {"meta": {"config": {k: v for k, v in asdict(cfg).items() if k != "sections"},
                                       "golden": golden_versions(), "pinned": pinned.VERSION,
                                       "prompts": {p: get_registry().get(p).version
                                                   for p in ("norms_qa", "build_spec", "judge")},
                                       "started": time.strftime("%Y-%m-%d %H:%M:%S")}}

    def section(name: str, fn, *a, **kw) -> None:
        if name not in cfg.sections:
            return
        t0 = time.perf_counter()
        report[name] = fn(*a, **kw)
        report[name]["_seconds"] = round(time.perf_counter() - t0, 2)
        log(f"  [{name}] {time.perf_counter() - t0:6.1f} с")

    needs_r = {"retrieval", "rag", "spec", "e2e", "judge"} & set(cfg.sections)
    retriever = retriever or (make_retriever(cfg.retriever) if needs_r else None)
    llm = llm or _llm(cfg.llm)
    section("calc", eval_calc)
    section("retrieval", eval_retrieval, retriever, golden)
    section("parser", eval_parser)
    oos = [r["text"] for r in load_guard_set() if r["label"] == "out_of_scope"]
    section("rag", eval_rag, retriever, llm, golden[: cfg.rag_questions], prompt_version=cfg.prompt_version,
            oos_questions=oos)
    section("spec", eval_spec, retriever)
    section("e2e", eval_e2e, retriever, llm)
    if "judge" in cfg.sections:
        judge_llm = judge_llm or (_llm("fake") if cfg.judge == "rule" else _llm("hf"))
        section("judge", eval_judge, retriever, judge_llm, golden, cfg.judge_questions)
    section("guard", eval_guard)
    report["meta"]["seconds"] = round(time.perf_counter() - t_all, 1)
    return report


def flatten(report: dict[str, Any]) -> dict[str, float]:
    """{"rag.grounded_rate": 1.0, ...} — только числовые метрики (для регрессионного барьера)."""
    out: dict[str, float] = {}

    def walk(prefix: str, d: Any) -> None:
        if isinstance(d, dict):
            for k, v in d.items():
                if k.startswith("_") or k == "meta":
                    continue
                walk(f"{prefix}.{k}" if prefix else k, v)
        elif isinstance(d, (int, float)) and not isinstance(d, bool):
            out[prefix] = float(d)
        elif isinstance(d, bool):
            out[prefix] = float(d)

    walk("", {k: v for k, v in report.items() if k != "meta"})
    return out
