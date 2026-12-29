"""TransformersLLM — тонкий адаптер над bimai.llm.HFLocalClient для лабы 12.3 (--local).

Загрузку модели, шаблон чата с инструментами и разбор <tool_call> делает HFLocalClient (гл. 07/11).
Адаптер сохраняет прежний интерфейс гл. 12: TransformersLLM(model, device) и chat(...).
Единственное, что он добавляет: в истории сообщений arguments прошлых вызовов приводятся к dict —
шаблону чата Qwen так удобнее (в формате OpenAI arguments — JSON-строка).
Для продакшена используйте сервер (vLLM/TensorRT-LLM) и OpenAICompatLLM / OpenAICompatClient.
"""
from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel

from bimai.interfaces import LLMResult


def _args_as_dict(m: dict[str, Any]) -> dict[str, Any]:
    if not m.get("tool_calls"):
        return m
    m = dict(m)
    calls = []
    for tc in m["tool_calls"]:
        fn = tc.get("function", tc)
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except json.JSONDecodeError:
                args = {"_raw": args}
        calls.append({"type": "function", "function": {"name": fn["name"], "arguments": args}})
    m["tool_calls"] = calls
    return m


class TransformersLLM:
    def __init__(self, model: str = "Qwen/Qwen3-0.6B", device: str | None = None):
        import torch

        from bimai.llm import HFLocalClient

        self.model = model
        # float32, как и раньше в гл. 12: на MPS/CPU у 0.6B-модели так стабильнее выбор инструментов
        self._llm = HFLocalClient(model, device=device, dtype=torch.float32)
        self.device = self._llm.device

    def chat(self, messages: list[dict[str, Any]], *, schema: type[BaseModel] | None = None,
             tools: list[dict[str, Any]] | None = None, temperature: float = 0.0,
             max_tokens: int = 512) -> LLMResult:
        return self._llm.chat([_args_as_dict(m) for m in messages], schema=schema, tools=tools,
                              temperature=temperature, max_tokens=max_tokens)
