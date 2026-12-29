"""ScriptedLLM — детерминированный тестовый двойник LLMClient (гл. 12).

Выдаёт заранее записанные ответы по очереди. Нужен, чтобы тесты и лабы проверяли логику агентов
(цикл инструментов, обработку ошибок, human-in-the-loop) без GPU, сети и случайности.

    llm = ScriptedLLM([
        tool_call("run_architect", apartment_mix="1room"),
        "Готово: проект собран.",
    ])
"""
from __future__ import annotations

import itertools
from typing import Any, Callable

from pydantic import BaseModel

from bimai.interfaces import LLMResult

ScriptItem = LLMResult | str | dict[str, Any] | list[dict[str, Any]] | Callable[..., LLMResult]
_ids = itertools.count(1)


def tool_call(name: str, **arguments: Any) -> dict[str, Any]:
    """Один вызов инструмента в нормализованном формате."""
    return {"id": f"call_{next(_ids)}", "name": name, "arguments": arguments}


class ScriptedLLM:
    """Реализует протокол LLMClient. Элементы сценария:
    - str — обычный текстовый ответ;
    - dict — один вызов инструмента (см. tool_call); list[dict] — несколько вызовов за ход;
    - LLMResult — как есть; callable(messages, tools) → LLMResult — «умный» ответ по контексту.
    Когда сценарий закончился: repeat_last=True повторяет последний элемент, иначе — IndexError.
    """

    def __init__(self, script: list[ScriptItem], *, model: str = "scripted-llm", repeat_last: bool = False):
        self.model = model
        self.script = list(script)
        self.repeat_last = repeat_last
        self.calls: list[dict[str, Any]] = []   # журнал: что агент отправлял модели
        self._i = 0

    def chat(self, messages: list[dict[str, Any]], *, schema: type[BaseModel] | None = None,
             tools: list[dict[str, Any]] | None = None, temperature: float = 0.0,
             max_tokens: int = 1024) -> LLMResult:
        self.calls.append({"messages": [dict(m) for m in messages],
                           "tools": [t["function"]["name"] for t in tools or []], "schema": schema})
        if self._i >= len(self.script):
            if not (self.repeat_last and self.script):
                raise IndexError("ScriptedLLM: сценарий закончился")
            item = self.script[-1]
        else:
            item = self.script[self._i]
            self._i += 1
        if callable(item) and not isinstance(item, (dict, list)):
            res = item(messages, tools)
        elif isinstance(item, LLMResult):
            res = item
        elif isinstance(item, str):
            res = LLMResult(text=item)
        elif isinstance(item, dict):
            res = LLMResult(text="", tool_calls=[item])
        else:
            res = LLMResult(text="", tool_calls=list(item))
        if schema is not None and res.parsed is None and res.text:
            res.parsed = schema.model_validate_json(res.text)
        res.model = self.model
        res.input_tokens = sum(len(str(m.get("content", ""))) for m in messages) // 4   # грубая оценка
        res.output_tokens = len(res.text) // 4
        return res

    @property
    def remaining(self) -> int:
        return len(self.script) - self._i
