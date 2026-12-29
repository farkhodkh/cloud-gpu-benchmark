# ch12/lab12_3_orchestrator.py
"""Лаба 12.3. Оркестратор: LLM-супервизор с инструментами, human-in-the-loop, обработка сбоев.

  python ch12/lab12_3_orchestrator.py          # ScriptedLLM — без GPU и сети
  python ch12/lab12_3_orchestrator.py --local  # + Qwen3-0.6B на CPU/MPS через transformers (~1 мин)
  python ch12/lab12_3_orchestrator.py --real   # + модель на OpenAI-совместимом сервере (vLLM, Ollama…)

Для --real задайте OPENAI_BASE_URL (например http://localhost:8000/v1) и NORMABIM_MODEL.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.agents import (ArchitectAgent, Decision, Orchestrator, ScriptedApprover, ScriptedLLM,  # noqa: E402
                          StageFailed, StructuralAgent, print_trace, tool_call)
from bimai.agents.loop import Step  # noqa: E402
from bimai.agents.orchestrator import PipelineState, summarize  # noqa: E402
from bimai.agents.sample import sample_spec  # noqa: E402

spec = sample_spec()


def show_step(s: Step) -> None:
    mark = "ok " if s.ok else "ERR"
    print(f"  [{mark}] {s.tool}({s.arguments}) → {s.result[:150]}")


# ---------------------------------------------------------------- A. супервизор + человек
print("=== A. LLM-супервизор (ScriptedLLM) + проверка человеком ===")
llm = ScriptedLLM([
    tool_call("run_architect", apartment_mix="penthouse"),     # ошибка: такого варианта нет
    tool_call("run_architect", apartment_mix="1room"),         # человек отклонит
    tool_call("run_architect", apartment_mix="1-2room"),       # исправлено по замечанию
    tool_call("run_structural"),
    [tool_call("run_loads"), tool_call("run_estimate")],       # два инструмента за один ход
    "Проект собран: квартиры 1–2-комн., фундаментная плита, все проверки p ≤ R пройдены.",
])
human = ScriptedApprover({"architect": [Decision(False, "нужны и двухкомнатные квартиры",
                                                 {"apartment_mix": "1-2room"})]})
orch = Orchestrator(approve=human)
state, res = orch.run_with_llm(spec, llm, on_step=show_step)
print("Итог LLM:", res.final_text)
print("Решения человека:", human.seen)
print(f"Обращений к LLM: {len(llm.calls)}; инструменты в запросе: {llm.calls[0]['tools']}")
print("Трасса:")
print_trace(state.trace)
print("Смета:", summarize("estimator", state.estimate))

# ---------------------------------------------------------------- B. агент-архитектор выбирает вариант через LLM
print("\n=== B. Выбор варианта планировки LLM-ом (choose_option) ===")
llm_b = ScriptedLLM([
    tool_call("choose_option", option="studio", reason="студии популярны"),   # вне перечня → ошибка схемы
    tool_call("choose_option", option="1-2room", reason="смешанная квартирография для семей"),
])
arch = ArchitectAgent(llm=llm_b).run(spec)
print("выбор:", arch.notes[0])
print("что агент вернул модели после ошибки:", llm_b.calls[1]["messages"][-1]["content"][:160])


# ---------------------------------------------------------------- C. сбой: агент вернул невалидные данные
print("\n=== C. Сбой: конструктор возвращает данные не по схеме ===")


class BrokenStructuralAgent(StructuralAgent):
    """Имитирует «галлюцинацию»: сечение колонны строкой, толщина плиты строкой без числа."""

    def run(self, spec, arch, *, overrides=None):
        good = super().run(spec, arch, overrides=overrides).model_dump()
        good["columns"][0]["section_m"] = "400x400"
        good["slabs"][0]["thickness_m"] = "двадцать сантиметров"
        return good


orch_c = Orchestrator(structural=BrokenStructuralAgent(), max_attempts=2)
st = PipelineState(spec)
orch_c.run_stage(st, "architect")
try:
    orch_c.run_stage(st, "structural")
except StageFailed as e:
    print("Остановлено:", e)
print_trace(st.trace)
print("Невалидный результат попал в состояние?", st.structure is not None)

# ---------------------------------------------------------------- D. реальная модель
if "--real" in sys.argv:
    print("\n=== D. Реальная модель ===")
    try:
        from bimai.agents.openai_compat import OpenAICompatLLM
        real = OpenAICompatLLM()
    except RuntimeError as e:
        print("Пропуск:", e)
    else:
        st_r, res_r = Orchestrator().run_with_llm(spec, real, on_step=show_step)
        print("Итог:", res_r.final_text)
        print_trace(st_r.trace)

# ---------------------------------------------------------------- E. маленькая локальная модель (CPU/MPS)
if "--local" in sys.argv:
    print("\n=== E. Qwen3-0.6B локально через transformers ===")
    from bimai.agents.hf_local import TransformersLLM
    small = TransformersLLM("Qwen/Qwen3-0.6B")
    st_l, res_l = Orchestrator().run_with_llm(spec, small, on_step=show_step)
    print("Итог модели:", res_l.final_text[:200])
    print_trace(st_l.trace)
    print("Все этапы выполнены:", all(getattr(st_l, f) is not None for f in ("architecture", "structure", "loads", "estimate")))
