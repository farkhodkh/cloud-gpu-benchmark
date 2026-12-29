"""Сквозной конвейер NormaBIM (гл. 16): текст запроса → пакет для BIM.

    текст ─► parse_request (гл. 09) ─► нет обязательных слотов? ──да──► вопросы пользователю (status=needs_input)
                                              │нет
                                              ▼
             build_spec: RAG по нормам + LLM, fallback (гл. 06–08) ─► ProjectSpec с Citation
                                              ▼
             Orchestrator: архитектор → конструктор → расчётчик → сметчик (гл. 12), approve — человек
                                              ▼
             design_to_commands → check_commands → BIMBackend (MockBackend / RevitBackend, гл. 13)
                                              ▼
             артефакты: design_package.json, commands.json, model.json, plan_*.svg, estimate.md,
                        explanatory_note.md (пояснительная записка), trace.json

    res = run("Жилой дом 9 этажей в Казани, 36×14 м, монолитный каркас, суглинок",
              llm=None, retriever=Bm25Retriever(chunks, mode="lemma"), out_dir="runs/ch16/kazan")
    res.status, res.key_facts, res.files

Диалог уточнений: run() вернул status="needs_input" и questions → пользователь ответил →
run(merge_answers(text, answers), ...). Ответы дописываются к исходному тексту и разбираются заново: правила
гл. 09 работают с полным текстом, а не с обрывками.

LLM необязательна: llm=None — детерминированный путь (build_spec mode="fallback"); числа в любом случае
считает код. Документ — учебный: подписывает проект инженер, а не модель.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from bimai.interfaces import BIMBackend, LLMClient, LLMResult, Retriever
from bimai.schemas import DesignPackage, ProjectRequest, ProjectSpec

Status = Literal["done", "needs_input", "out_of_scope", "failed"]


@dataclass
class RunResult:
    status: Status
    text: str
    trace_id: str
    request: ProjectRequest | None = None
    questions: list[str] = field(default_factory=list)
    package: DesignPackage | None = None
    artifacts_dir: Path | None = None
    files: dict[str, str] = field(default_factory=dict)
    trace: list[dict[str, Any]] = field(default_factory=list)       # [{"step", "seconds", "detail"}]
    llm_usage: dict[str, Any] = field(default_factory=dict)
    key_facts: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    error: str = ""

    def summary(self) -> dict[str, Any]:
        return {"status": self.status, "trace_id": self.trace_id, "questions": self.questions,
                "key_facts": self.key_facts, "files": self.files, "trace": self.trace,
                "llm_usage": self.llm_usage, "warnings": self.warnings, "error": self.error}


class _CountingLLM:
    """Считает вызовы и токены LLM по этапам конвейера (для трассы и оценки стоимости)."""

    def __init__(self, inner: LLMClient):
        self.inner, self.model = inner, getattr(inner, "model", "llm")
        self.stage = ""
        self.usage: dict[str, dict[str, float]] = {}

    def chat(self, messages: list[dict[str, Any]], **kw: Any) -> LLMResult:
        res = self.inner.chat(messages, **kw)
        u = self.usage.setdefault(self.stage or "other", {"calls": 0, "in": 0, "out": 0, "seconds": 0.0})
        u["calls"] += 1
        u["in"] += res.input_tokens
        u["out"] += res.output_tokens
        u["seconds"] += res.latency_s
        return res


def merge_answers(text: str, answers: list[str] | dict[str, str] | str) -> str:
    """Исходный текст + ответы на уточняющие вопросы → новый текст запроса."""
    if isinstance(answers, dict):
        answers = list(answers.values())
    if isinstance(answers, str):
        answers = [answers]
    extra = "; ".join(a.strip().rstrip(".") for a in answers if a and a.strip())
    return f"{text.rstrip().rstrip('.')}. {extra}" if extra else text


def key_facts(pkg: DesignPackage) -> dict[str, Any]:
    """Ключевые числа пакета — то, что проверяют e2e-эталон (e2e.jsonl) и человек при приёмке."""
    req, site = pkg.spec.request, pkg.spec.request.site
    snow = next((i for i in pkg.loads.items if i.kind == "snow"), None)
    wind = next((i for i in pkg.loads.items if i.kind == "wind"), None)
    r0 = next((r.value for r in pkg.spec.requirements if r.topic == "основание" and r.unit == "кПа"), None)
    r0tr = next((r.value for r in pkg.spec.requirements if r.topic == "тепловая защита"), None)
    checks = pkg.loads.foundation_checks
    return {
        "city": site.city, "snow_district": site.snow_district, "wind_district": site.wind_district,
        "frost_depth_m": site.frost_depth_m, "soil": site.soil,
        "Sg_kpa": snow.normative_kpa if snow else None, "w0_kpa": wind.normative_kpa if wind else None,
        "R0_kpa": r0, "R0tr": r0tr,
        "levels": sum(1 for lv in pkg.architecture.levels if lv.height_m > 0),
        "structural_system": str(pkg.structure.system),
        "foundation_types": sorted({f.kind for f in pkg.structure.foundations}),
        "foundation_depth_m": max((f.depth_m for f in pkg.structure.foundations), default=None),
        "max_utilization": round(max((c.utilization for c in checks), default=0.0), 3),
        "all_checks_ok": all(c.ok for c in checks),
        "bim_commands": len(pkg.bim_commands),
        "estimate_total_rub": round(pkg.estimate.total_rub),
        "requirements": len(pkg.spec.requirements),
        "cited_requirements": sum(1 for r in pkg.spec.requirements if r.citations),
    }


def run(text: str, *, llm: LLMClient | None, retriever: Retriever, backend: BIMBackend | None = None,
        approve: Callable | None = None, out_dir: str | Path | None = None, spec_mode: str | None = None,
        parse_with_llm: bool = False, trace_id: str | None = None,
        on_step: Callable[[str, str], None] | None = None) -> RunResult:
    """Один проход конвейера. out_dir=None — без записи файлов. spec_mode по умолчанию: "auto" при llm,
    "fallback" без llm. on_step(step, detail) — колбэк прогресса (design-сервис пишет его в статус задания)."""
    from bimai.agents import Orchestrator
    from bimai.agents.orchestrator import StageFailed
    from bimai.bim import MockBackend, apply_all, check_commands, design_to_commands, errors
    from bimai.nlp.parser import parse_request
    from bimai.rag import SpecTrace, build_spec

    tid = trace_id or uuid.uuid4().hex[:12]
    res = RunResult("failed", text, tid)
    counting = _CountingLLM(llm) if llm is not None else None
    t_all = time.perf_counter()

    def step(name: str, t0: float, detail: str) -> None:
        res.trace.append({"step": name, "seconds": round(time.perf_counter() - t0, 4), "detail": detail})
        if on_step:
            on_step(name, detail)

    # 1. разбор запроса
    t0 = time.perf_counter()
    if counting:
        counting.stage = "parse"
    pr = parse_request(text, counting if (counting and parse_with_llm) else None)
    res.request = pr.request
    res.warnings += pr.warnings
    step("parse", t0, f"in_scope={pr.in_scope}, missing={pr.request.missing}, llm={pr.llm_called}")
    if not pr.in_scope:
        res.status, res.questions = "out_of_scope", pr.questions
        return _finish(res, counting, t_all)
    if pr.request.missing:
        res.status, res.questions = "needs_input", pr.questions
        return _finish(res, counting, t_all)

    # 2. спецификация: RAG по нормам
    t0 = time.perf_counter()
    if counting:
        counting.stage = "spec"
    mode = spec_mode or ("auto" if llm is not None else "fallback")
    st_trace = SpecTrace()
    # значения по умолчанию необязательных слотов (DEFAULTS гл. 09) подставляем ЯВНО и один раз: тогда
    # спецификация (лифты, высота здания) и агенты считают по одной и той же высоте этажа
    from bimai.nlp.parser import DEFAULTS
    req = pr.request.model_copy(update={k: v for k, v in DEFAULTS.items() if getattr(pr.request, k) is None})
    res.request = req
    spec: ProjectSpec = build_spec(req, counting, retriever, mode=mode, trace=st_trace)
    spec = spec.model_copy(update={"assumptions": spec.assumptions + pr.assumptions})
    src = {}
    for row in st_trace.rows:
        src[row["source"].split(" ")[0]] = src.get(row["source"].split(" ")[0], 0) + 1
    step("spec", t0, f"mode={mode}, требований {len(spec.requirements)}, тем по источнику {src}, "
                     f"открытых вопросов {len(spec.open_questions)}")

    # 3. агенты
    t0 = time.perf_counter()
    try:
        state = Orchestrator(approve=approve).run(spec)
    except StageFailed as e:
        res.error = str(e)
        step("agents", t0, f"ошибка: {e}")
        return _finish(res, counting, t_all)
    step("agents", t0, "; ".join(f"{e.stage}:{e.status}" for e in state.trace if e.status in ("ok", "rejected")))

    # 4. BIM-команды, проверка, исполнение
    t0 = time.perf_counter()
    cmds = design_to_commands(state.architecture, state.structure, state.loads)
    errs = errors(check_commands(cmds))
    if errs:
        res.error = f"команды BIM не прошли проверку: {[str(e) for e in errs[:3]]}"
        step("bim", t0, res.error)
        return _finish(res, counting, t_all)
    backend = backend or MockBackend()
    stats = apply_all(backend, cmds, f"NormaBIM {tid}: {pr.request.site.city}, {pr.request.floors} эт.")
    done = (f"создано {stats['created']}, ошибок {stats['failed']}" if "created" in stats
            else f"запланировано вызовов {stats.get('planned_calls')} (dry run)")
    step("bim", t0, f"{getattr(backend, 'name', type(backend).__name__)}: команд {len(cmds)}, {done}")

    res.package = DesignPackage(spec=spec, architecture=state.architecture, structure=state.structure,
                                loads=state.loads, estimate=state.estimate, bim_commands=cmds, trace_id=tid)
    res.key_facts = key_facts(res.package)
    res.status = "done"

    # 5. артефакты
    if out_dir is not None:
        t0 = time.perf_counter()
        res.artifacts_dir = Path(out_dir)
        res.files = write_artifacts(res, backend, st_trace)
        step("artifacts", t0, f"файлов {len(res.files)} в {out_dir}")
    return _finish(res, counting, t_all)


def _finish(res: RunResult, counting: _CountingLLM | None, t_all: float) -> RunResult:
    res.llm_usage = {"model": counting.model, "by_stage": counting.usage} if counting else {"model": None}
    res.trace.append({"step": "total", "seconds": round(time.perf_counter() - t_all, 4), "detail": res.status})
    if res.artifacts_dir is not None:          # трасса пишется последней — с итоговым временем
        p = res.artifacts_dir / "trace.json"
        p.write_text(json.dumps(res.summary(), ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        res.files["trace"] = str(p)
    return res


# ---------------------------------------------------------------- артефакты


def _rub(x: float) -> str:
    return f"{x:,.0f}".replace(",", " ")


def estimate_md(pkg: DesignPackage) -> str:
    e = pkg.estimate
    lines = [f"# Укрупнённая смета (учебная)\n", f"Уровень цен: {e.price_level}. Расценки — учебный справочник UN-08.\n",
             "| Код | Работа | Ед. | Кол-во | Цена, ₽ | Сумма, ₽ |", "|---|---|---|---:|---:|---:|"]
    lines += [f"| {x.code} | {x.name} | {x.unit} | {x.qty:g} | {_rub(x.unit_price_rub)} | {_rub(x.total_rub)} |"
              for x in e.lines]
    lines += ["", f"| Статья | Сумма, ₽ |", "|---|---:|", f"| Прямые затраты (ПЗ) | {_rub(e.direct_costs_rub)} |",
              f"| Накладные расходы 12 % от ПЗ | {_rub(e.overhead_rub)} |",
              f"| Сметная прибыль 8 % от (ПЗ + НР) | {_rub(e.profit_rub)} |",
              f"| НДС 22 % | {_rub(e.vat_rub)} |", f"| **Итого с НДС** | **{_rub(e.total_rub)}** |"]
    return "\n".join(lines) + "\n"


def _cites(cits) -> str:
    return ", ".join(f"{c.doc_id} п. {c.clause_id}" for c in cits) or "—"


def explanatory_note(pkg: DesignPackage, res: RunResult) -> str:
    """Пояснительная записка (раздел ПЗ по мотивам UN-07): исходные данные, требования норм со ссылками,
    принятые решения, результаты расчётов, открытые вопросы."""
    spec, req, a, s, ld = pkg.spec, pkg.spec.request, pkg.architecture, pkg.structure, pkg.loads
    f = res.key_facts
    out = [f"# Пояснительная записка (черновик NormaBIM, trace {pkg.trace_id})", "",
           "> Учебный документ, сформирован автоматически по учебному корпусу норм UN-01…UN-09. Значения норм — "
           "«по мотивам» действующих СП. Перед использованием проверить по официальным редакциям. Решения "
           "принимает и подписывает ответственный инженер (ГИП), а не программа.", "",
           "## 1. Исходные данные", f"Запрос заказчика: «{req.raw_text}».", "",
           "| Параметр | Значение |", "|---|---|",
           f"| Назначение | {req.building_type} |", f"| Этажность | {req.floors} |",
           f"| Высота этажа | {a.levels[0].height_m:g} м |", f"| Размеры в плане | {req.length_m:g} × {req.width_m:g} м |",
           f"| Конструктивная система | {req.structural_system} |", f"| Город | {req.site.city} |",
           f"| Грунт основания | {req.site.soil} |", ""]
    if spec.assumptions:
        out += ["Принятые допущения:"] + [f"- {x}" for x in spec.assumptions] + [""]
    out += ["## 2. Климатические и инженерно-геологические условия",
            f"- снеговой район {f['snow_district']}, Sg = {f['Sg_kpa']} кПа; ветровой район {f['wind_district']}, "
            f"w0 = {f['w0_kpa']} кПа;",
            f"- нормативная глубина промерзания {f['frost_depth_m']} м; R0 грунта = {f['R0_kpa']} кПа;",
            f"- требуемое сопротивление теплопередаче наружных стен R0тр = {f['R0tr']} м²·°С/Вт.", "",
            "## 3. Применённые требования норм", "", "| Тема | Требование | Ссылки |", "|---|---|---|"]
    out += [f"| {r.topic} | {r.statement} | {_cites(r.citations)} |" for r in spec.requirements]
    out += ["", "## 4. Объёмно-планировочные решения",
            f"Этажей {f['levels']}, осей {len(a.grid.x_m)}×{len(a.grid.y_m)} (шаг по X "
            f"{a.grid.x_m[1] - a.grid.x_m[0]:g} м), помещений {len(a.rooms)}, проёмов {len(a.openings)}."]
    out += [f"- {n}" for n in a.notes]
    out += ["", "## 5. Конструктивные решения",
            f"Система {s.system}; материалы: " + ", ".join(f"{k} {v}" for k, v in s.materials.items()) + ".",
            f"Колонн {len(s.columns)}, плит {len(s.slabs)} (h = {s.slabs[0].thickness_m:g} м), фундаменты "
            f"{f['foundation_types']} × {len(s.foundations)}, глубина заложения {f['foundation_depth_m']} м."]
    out += [f"- {n}" for n in s.notes]
    out += ["", "## 6. Нагрузки", "", "| Нагрузка | Вид | Нормативная, кПа | γf | Расчётная, кПа | Ссылка |",
            "|---|---|---:|---:|---:|---|"]
    out += [f"| {i.name} | {i.kind} | {i.normative_kpa:g} | {i.gamma_f:g} | {i.design_kpa:g} | "
            f"{_cites([i.citation] if i.citation else [])} |" for i in ld.items]
    worst = sorted(ld.foundation_checks, key=lambda c: -c.utilization)[:5]
    out += ["", "## 7. Проверка основания (p ≤ R)", "",
            "| Фундамент | N, кН | A, м² | p, кПа | R, кПа | p/R | Итог |", "|---|---:|---:|---:|---:|---:|---|"]
    out += [f"| {c.foundation_id} | {c.design_load_kn:g} | {c.base_area_m2:g} | {c.pressure_kpa:g} | "
            f"{c.soil_resistance_kpa:g} | {c.utilization:.3f} | {'OK' if c.ok else 'НЕ ПРОШЛА'} |" for c in worst]
    if len(ld.foundation_checks) > len(worst):
        out.append(f"\nПоказаны 5 самых нагруженных из {len(ld.foundation_checks)}.")
    out += [f"- {n}" for n in ld.notes]
    out += ["", "## 8. Стоимость (укрупнённо)",
            f"Итого с НДС {_rub(pkg.estimate.total_rub)} ₽ ({pkg.estimate.price_level}); подробно — estimate.md.", "",
            "## 9. Состав документации (UN-07)"]
    out += [f"- {d.code} — {d.title}" for d in spec.sections] or ["- (разделы не найдены поиском)"]
    out += ["", "## 10. Открытые вопросы и что проверить человеку"]
    out += [f"- {q}" for q in spec.open_questions] or ["- нет"]
    out += ["- проверить исходные данные изысканий (грунт принят по запросу, не по отчёту);",
            "- проверить расчёт каркаса в сертифицированной программе (здесь — оценки);",
            "- согласовать планировки с заказчиком; подпись ответственного инженера обязательна."]
    return "\n".join(out) + "\n"


def write_artifacts(res: RunResult, backend: Any, spec_trace: Any) -> dict[str, str]:
    from bimai.bim import plan_svg

    pkg, d = res.package, res.artifacts_dir
    assert pkg is not None and d is not None
    d.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}

    def put(key: str, name: str, content: str) -> None:
        (d / name).write_text(content, encoding="utf-8")
        files[key] = str(d / name)

    put("design_package", "design_package.json", pkg.model_dump_json(indent=1))
    put("commands", "commands.json", json.dumps([c.model_dump() for c in pkg.bim_commands], ensure_ascii=False,
                                                indent=1))
    if hasattr(backend, "save_json"):
        backend.save_json(d / "model.json")
        files["model"] = str(d / "model.json")
    elif hasattr(backend, "calls"):
        put("revit_calls", "revit_dryrun.cs.txt", "\n".join(backend.calls))
    req = pkg.spec.request
    floors = [lv.name for lv in pkg.architecture.levels if lv.height_m > 0]
    for lv in dict.fromkeys([floors[0], floors[min(1, len(floors) - 1)]]):
        put(f"plan_{lv}", f"plan_{lv}.svg", plan_svg(pkg.bim_commands, lv, title=f"NormaBIM — план {lv}, "
                                                     f"{req.site.city}, {req.length_m:g}×{req.width_m:g} м"))
    put("estimate", "estimate.md", estimate_md(pkg))
    put("explanatory_note", "explanatory_note.md", explanatory_note(pkg, res))
    put("spec_trace", "spec_trace.json", json.dumps(spec_trace.rows, ensure_ascii=False, indent=1))
    return files
