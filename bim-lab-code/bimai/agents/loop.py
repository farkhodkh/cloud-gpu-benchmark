"""Цикл агента с вызовом инструментов (гл. 12): план → вызов инструмента → наблюдение → …

    messages ──► LLM ──► tool_calls? ──нет──► финальный ответ
                  ▲          │да
                  │          ▼
                  └── результат инструмента (или текст ошибки валидации)

Аргументы каждого вызова проверяются pydantic-моделью инструмента. Ошибка не роняет программу:
её текст возвращается модели как результат инструмента, и модель может исправиться.

Формат tool_calls в LLMResult: [{"id": "...", "name": "...", "arguments": {...}}]. Допускается и формат
OpenAI ({"id", "function": {"name", "arguments": "<json>"}}) — normalize_tool_call приводит оба к одному.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from pydantic import BaseModel, ValidationError, create_model

from bimai.interfaces import LLMClient


@dataclass
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[[BaseModel], Any]

    def spec(self) -> dict[str, Any]:
        """Описание инструмента в формате OpenAI-совместимых API (vLLM, Ollama, NIM, OpenAI)."""
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": self.args_model.model_json_schema()}}


class AgentLoopError(RuntimeError):
    pass


def normalize_tool_call(tc: dict[str, Any]) -> tuple[str, str, dict[str, Any] | str]:
    """→ (id, name, arguments). arguments остаётся строкой, если JSON не разобрался."""
    if "function" in tc:
        name = tc["function"]["name"]
        args: Any = tc["function"].get("arguments", {})
    else:
        name, args = tc["name"], tc.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args or "{}")
        except json.JSONDecodeError:
            pass
    return str(tc.get("id", name)), name, args


@dataclass
class Step:
    tool: str
    arguments: Any
    ok: bool
    result: str


@dataclass
class LoopResult:
    final_text: str
    steps: list[Step] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)


def execute_tool(tools: dict[str, Tool], name: str, args: Any) -> tuple[bool, str]:
    """Проверка аргументов и запуск инструмента. Возвращает (ok, текст для модели)."""
    tool = tools.get(name)
    if tool is None:
        return False, f"ошибка: инструмента '{name}' нет; доступны: {', '.join(tools)}"
    try:
        parsed = tool.args_model.model_validate(args if isinstance(args, dict) else {})
        if not isinstance(args, dict):
            raise ValueError(f"аргументы должны быть JSON-объектом, получено: {args!r}")
    except (ValidationError, ValueError) as e:
        msg = e.errors(include_url=False) if isinstance(e, ValidationError) else str(e)
        return False, f"ошибка аргументов {name}: {msg}"
    try:
        out = tool.fn(parsed)
    except Exception as e:  # noqa: BLE001 — любую ошибку инструмента показываем модели
        return False, f"ошибка выполнения {name}: {type(e).__name__}: {e}"
    return True, out if isinstance(out, str) else json.dumps(out, ensure_ascii=False, default=str)


def run_tool_loop(llm: LLMClient, messages: list[dict[str, Any]], tools: list[Tool], *,
                  max_steps: int = 10, on_step: Callable[[Step], None] | None = None) -> LoopResult:
    by_name = {t.name: t for t in tools}
    specs = [t.spec() for t in tools]
    msgs = list(messages)
    steps: list[Step] = []
    for _ in range(max_steps):
        res = llm.chat(msgs, tools=specs, temperature=0.0)
        if not res.tool_calls:
            msgs.append({"role": "assistant", "content": res.text})
            return LoopResult(res.text, steps, msgs)
        calls = [normalize_tool_call(tc) for tc in res.tool_calls]
        msgs.append({"role": "assistant", "content": res.text or "", "tool_calls": [
            {"id": cid, "type": "function",
             "function": {"name": n, "arguments": json.dumps(a, ensure_ascii=False) if isinstance(a, dict) else str(a)}}
            for cid, n, a in calls]})
        for cid, name, args in calls:
            ok, out = execute_tool(by_name, name, args)
            step = Step(name, args, ok, out)
            steps.append(step)
            if on_step:
                on_step(step)
            msgs.append({"role": "tool", "tool_call_id": cid, "content": out})
    raise AgentLoopError(f"агент не закончил за {max_steps} шагов")


# ------------------------------------------------------------------ выбор из перечисленных вариантов


@dataclass
class Choice:
    option: str
    reason: str
    source: Literal["override", "llm", "default"]


def choose_option(llm: LLMClient | None, question: str, options: dict[str, str], default: str, *,
                  context: str = "", retries: int = 1) -> Choice:
    """LLM выбирает ОДИН вариант из перечня через инструмент choose_option.

    Модель не может вернуть произвольное значение: схема аргументов — Literal[варианты].
    Без LLM, при ошибке или после исчерпания попыток — вариант по умолчанию (детерминированный путь).
    """
    if llm is None:
        return Choice(default, "LLM не подключена — вариант по умолчанию", "default")
    keys = tuple(options)
    args_model = create_model("ChooseOption", option=(Literal[keys], ...), reason=(str, ""))  # type: ignore[valid-type]
    tool = Tool("choose_option", "Выбрать один вариант из перечня и кратко объяснить почему.", args_model,
                lambda a: "ok")
    menu = "\n".join(f"- {k}: {v}" for k, v in options.items())
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "Ты помощник проектировщика. Выбирай только из перечня, вызывая choose_option. "
                                      "Числа не придумывай: их считает программа."},
        {"role": "user", "content": f"{question}\n{context}\nВарианты:\n{menu}"},
    ]
    for _ in range(retries + 1):
        res = llm.chat(msgs, tools=[tool.spec()], temperature=0.0)
        if not res.tool_calls:
            msgs.append({"role": "assistant", "content": res.text})
            msgs.append({"role": "user", "content": "Ответ нужен вызовом choose_option."})
            continue
        cid, name, args = normalize_tool_call(res.tool_calls[0])
        ok, out = execute_tool({"choose_option": tool}, name, args)
        if ok:
            parsed = args_model.model_validate(args)
            return Choice(parsed.option, parsed.reason, "llm")  # type: ignore[attr-defined]
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False, default=str)}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": out})
    return Choice(default, "LLM не дала корректного выбора — вариант по умолчанию", "default")
