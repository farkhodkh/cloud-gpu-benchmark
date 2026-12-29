"""Оркестратор агентов проектирования (гл. 12).

Два режима:
1. run(spec) — конвейер (pipeline): архитектор → конструктор → расчётчик → сметчик. Порядок задан кодом.
2. run_with_llm(spec, llm) — супервизор: LLM сама решает, какой инструмент вызвать следующим
   (run_architect, run_structural, …). Инструменты — те же детерминированные агенты.

В обоих режимах после каждого этапа:
- выход проверяется pydantic-схемой (ArchitecturalDesign, …) — мусор дальше не проходит;
- событие пишется в трассу (trace): этап, попытка, статус, время, подробности;
- вызывается approve(stage, output) — точка контроля человеком (human-in-the-loop). Человек может
  отклонить результат и передать overrides (например, {"apartment_mix": "1-2room"}).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from pydantic import BaseModel, ValidationError

from bimai.interfaces import LLMClient
from bimai.schemas import ArchitecturalDesign, Estimate, LoadReport, ProjectSpec, StructuralDesign

from .architect import LAYOUTS, ArchitectAgent
from .calculators import EstimatorAgent, LoadsAgent
from .loop import LoopResult, Tool, run_tool_loop
from .structural import StructuralAgent

STAGES = ("architect", "structural", "loads", "estimator")
MODELS: dict[str, type[BaseModel]] = {"architect": ArchitecturalDesign, "structural": StructuralDesign,
                                      "loads": LoadReport, "estimator": Estimate}
FIELD = {"architect": "architecture", "structural": "structure", "loads": "loads", "estimator": "estimate"}
REQUIRES = {"architect": [], "structural": ["architect"], "loads": ["architect", "structural"],
            "estimator": ["architect", "structural"]}


@dataclass
class Decision:
    approved: bool = True
    feedback: str = ""
    overrides: dict[str, Any] = field(default_factory=dict)


Approver = Callable[[str, BaseModel], Decision]


def auto_approve(stage: str, output: BaseModel) -> Decision:
    return Decision(True)


class ScriptedApprover:
    """Заранее записанные решения человека: {этап: [Decision, ...]}. Если решений нет — «одобрено»."""

    def __init__(self, decisions: dict[str, list[Decision]]):
        self.decisions = {k: list(v) for k, v in decisions.items()}
        self.seen: list[tuple[str, bool]] = []

    def __call__(self, stage: str, output: BaseModel) -> Decision:
        queue = self.decisions.get(stage) or []
        d = queue.pop(0) if queue else Decision(True)
        self.seen.append((stage, d.approved))
        return d


def console_approver(stage: str, output: BaseModel) -> Decision:
    """Интерактивная проверка в терминале: Enter — одобрить, любой текст — отклонить с комментарием.
    Формат комментария с изменениями: 'apartment_mix=1-2room'."""
    print(f"\n[{stage}] {summarize(stage, output)}")
    ans = input("Одобрить? Enter — да, иначе комментарий: ").strip()
    if not ans:
        return Decision(True)
    ov = dict(kv.split("=", 1) for kv in ans.split() if "=" in kv)
    return Decision(False, ans, ov)


@dataclass
class TraceEvent:
    stage: str
    attempt: int
    status: Literal["ok", "invalid", "error", "approved", "rejected"]
    seconds: float
    detail: str = ""


class StageFailed(RuntimeError):
    def __init__(self, stage: str, message: str):
        super().__init__(f"этап {stage}: {message}")
        self.stage = stage


class StageRejected(RuntimeError):
    def __init__(self, stage: str, decision: Decision):
        super().__init__(f"этап {stage} отклонён человеком: {decision.feedback}")
        self.stage, self.decision = stage, decision


@dataclass
class PipelineState:
    spec: ProjectSpec
    architecture: ArchitecturalDesign | None = None
    structure: StructuralDesign | None = None
    loads: LoadReport | None = None
    estimate: Estimate | None = None
    trace: list[TraceEvent] = field(default_factory=list)

    def done(self, stage: str) -> bool:
        return getattr(self, FIELD[stage]) is not None


def summarize(stage: str, out: BaseModel) -> str:
    """Короткая сводка этапа — её видит человек и (в режиме супервизора) LLM."""
    if isinstance(out, ArchitecturalDesign):
        l1 = [r for r in out.rooms if r.level == "L1" and r.name.startswith("Кв.")]
        return (f"этажей {sum(lv.height_m > 0 for lv in out.levels)}, осей {len(out.grid.x_m)}×{len(out.grid.y_m)}, "
                f"стен {len(out.walls)}, проёмов {len(out.openings)}, помещений {len(out.rooms)}, "
                f"квартир на этаже {len(l1)} ({', '.join(sorted({r.name.split('(')[1][:-1] for r in l1}))})")
    if isinstance(out, StructuralDesign):
        kinds = sorted({f.kind for f in out.foundations})
        return (f"колонн {len(out.columns)}, плит {len(out.slabs)} (h = {out.slabs[0].thickness_m:g} м), "
                f"фундаменты {kinds} × {len(out.foundations)}")
    if isinstance(out, LoadReport):
        u = max(c.utilization for c in out.foundation_checks)
        return f"нагрузок {len(out.items)}, проверок {len(out.foundation_checks)}, max p/R = {u:.3f}, " \
               f"все OK: {all(c.ok for c in out.foundation_checks)}"
    if isinstance(out, Estimate):
        def rub(x: float) -> str:
            return f"{x:,.0f}".replace(",", " ") + " ₽"
        return f"строк {len(out.lines)}, ПЗ {rub(out.direct_costs_rub)}, итого с НДС {rub(out.total_rub)}"
    return type(out).__name__


class Orchestrator:
    def __init__(self, architect: ArchitectAgent | None = None, structural: StructuralAgent | None = None,
                 loads: LoadsAgent | None = None, estimator: EstimatorAgent | None = None, *,
                 approve: Approver | None = None, max_attempts: int = 3):
        self.agents = {"architect": architect or ArchitectAgent(), "structural": structural or StructuralAgent(),
                       "loads": loads or LoadsAgent(), "estimator": estimator or EstimatorAgent()}
        self.approve = approve or auto_approve
        self.max_attempts = max_attempts

    # ---------------------------------------------------------------- один этап
    def _call(self, stage: str, st: PipelineState, overrides: dict[str, Any]) -> Any:
        missing = [r for r in REQUIRES[stage] if not st.done(r)]
        if missing:
            raise StageFailed(stage, f"сначала нужно выполнить: {missing}")
        a = self.agents[stage]
        if stage == "architect":
            return a.run(st.spec, overrides=overrides)
        if stage == "structural":
            return a.run(st.spec, st.architecture, overrides=overrides)
        return a.run(st.spec, st.architecture, st.structure, overrides=overrides)

    def run_stage(self, st: PipelineState, stage: str, overrides: dict[str, Any] | None = None, *,
                  retry_on_reject: bool = True) -> BaseModel:
        ov = dict(overrides or {})
        model = MODELS[stage]
        done_before = sum(1 for e in st.trace if e.stage == stage and e.status in ("ok", "invalid", "error"))
        for attempt in range(done_before + 1, done_before + self.max_attempts + 1):
            t0 = time.perf_counter()
            try:
                raw = self._call(stage, st, ov)
                # повторная валидация: агент мог вернуть dict, model_construct(...) без проверки или чужую модель
                out = model.model_validate(raw.model_dump() if isinstance(raw, BaseModel) else raw)
            except ValidationError as e:
                first = e.errors(include_url=False)[0]
                st.trace.append(TraceEvent(stage, attempt, "invalid", time.perf_counter() - t0,
                                           f"ошибок схемы: {e.error_count()}, первая: {'.'.join(map(str, first['loc']))}: {first['msg']}"))
                continue
            except StageFailed:
                raise
            except Exception as e:  # noqa: BLE001
                st.trace.append(TraceEvent(stage, attempt, "error", time.perf_counter() - t0, f"{type(e).__name__}: {e}"))
                raise StageFailed(stage, f"{type(e).__name__}: {e}") from e
            st.trace.append(TraceEvent(stage, attempt, "ok", time.perf_counter() - t0, summarize(stage, out)))
            d = self.approve(stage, out)
            if d.approved:
                st.trace.append(TraceEvent(stage, attempt, "approved", 0.0, d.feedback))
                self._store(st, stage, out)
                return out
            st.trace.append(TraceEvent(stage, attempt, "rejected", 0.0, f"{d.feedback} {d.overrides or ''}".strip()))
            if not retry_on_reject:
                raise StageRejected(stage, d)
            ov.update(d.overrides)
        raise StageFailed(stage, f"нет одобренного валидного результата за {self.max_attempts} попыток")

    @staticmethod
    def _store(st: PipelineState, stage: str, out: BaseModel) -> None:
        setattr(st, FIELD[stage], out)
        # изменился этап — результаты зависимых этапов устарели
        for s in STAGES[STAGES.index(stage) + 1:]:
            if stage in REQUIRES[s]:
                setattr(st, FIELD[s], None)

    # ---------------------------------------------------------------- режим конвейера
    def run(self, spec: ProjectSpec, overrides: dict[str, dict[str, Any]] | None = None) -> PipelineState:
        st = PipelineState(spec)
        for stage in STAGES:
            self.run_stage(st, stage, (overrides or {}).get(stage))
        return st

    # ---------------------------------------------------------------- режим супервизора (LLM + инструменты)
    def tools(self, st: PipelineState) -> list[Tool]:
        class ArchArgs(BaseModel):
            apartment_mix: Literal[tuple(LAYOUTS)] | None = None  # type: ignore[valid-type]

        class StructArgs(BaseModel):
            foundation: Literal["pad", "strip", "slab"] | None = None

        class NoArgs(BaseModel):
            pass

        def runner(stage: str):
            def fn(args: BaseModel) -> dict[str, Any]:
                ov = {k: v for k, v in args.model_dump().items() if v is not None}
                try:
                    out = self.run_stage(st, stage, ov, retry_on_reject=False)
                except StageRejected as e:
                    return {"status": "rejected", "feedback": e.decision.feedback,
                            "suggested_arguments": e.decision.overrides}
                return {"status": "approved", "summary": summarize(stage, out)}
            return fn

        return [
            Tool("run_architect", "Агент-архитектор: оси, уровни, стены, проёмы, помещения. "
                 f"apartment_mix — вариант квартирографии: {LAYOUTS}", ArchArgs, runner("architect")),
            Tool("run_structural", "Агент-конструктор: колонны, плиты, фундаменты (нужен run_architect). "
                 "foundation — желаемый тип фундамента, если указал человек", StructArgs, runner("structural")),
            Tool("run_loads", "Агент-расчётчик: сбор нагрузок и проверка p ≤ R (нужны архитектура и конструкции)",
                 NoArgs, runner("loads")),
            Tool("run_estimate", "Агент-сметчик: объёмы и смета по УР (нужны архитектура и конструкции)",
                 NoArgs, runner("estimator")),
        ]

    SYSTEM_PROMPT = (
        "Ты главный инженер проекта NormaBIM. Выполни проект по спецификации, вызывая инструменты: "
        "run_architect → run_structural → run_loads → run_estimate. Числа не придумывай — их считают инструменты. "
        "Если результат отклонён человеком, учти feedback и suggested_arguments и вызови инструмент снова. "
        "Если инструмент вернул ошибку аргументов — исправь аргументы. В конце кратко подведи итог."
    )

    def run_with_llm(self, spec: ProjectSpec, llm: LLMClient, *, max_steps: int = 12, max_nudges: int = 3,
                     on_step: Callable | None = None) -> tuple[PipelineState, LoopResult]:
        """Цикл супервизора. Если модель «закончила», не выполнив все этапы (частый сбой маленьких моделей),
        оркестратор напоминает ей об этом до max_nudges раз — проверка завершённости делается кодом, а не LLM."""
        st = PipelineState(spec)
        tools = self.tools(st)
        msgs = [{"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": f"Спецификация: {spec.request.raw_text}. "
                                            f"Требований норм: {len(spec.requirements)}."}]
        steps: list = []
        for nudge in range(max_nudges + 1):
            res = run_tool_loop(llm, msgs, tools, max_steps=max_steps, on_step=on_step)
            steps += res.steps
            msgs = res.messages
            missing = [s for s in STAGES if not st.done(s)]
            if not missing:
                break
            st.trace.append(TraceEvent("supervisor", nudge + 1, "rejected", 0.0, f"не выполнены этапы: {missing}"))
            msgs.append({"role": "user", "content": f"Работа не закончена: не выполнены этапы {missing}. "
                                                    f"Вызови нужные инструменты."})
        return st, LoopResult(res.final_text, steps, msgs)


def print_trace(trace: list[TraceEvent]) -> None:
    print(f"{'этап':<11}{'поп.':>4}  {'статус':<9}{'сек':>7}  подробности")
    for e in trace:
        print(f"{e.stage:<11}{e.attempt:>4}  {e.status:<9}{e.seconds:>7.3f}  {e.detail}")
