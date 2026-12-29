"""OpenAICompatLLM — тонкий адаптер над bimai.llm.OpenAICompatClient для лабы 12.3 (--real).

Подходит для любого OpenAI-совместимого сервера (vLLM, SGLang, Ollama, llama.cpp, NIM, TensorRT-LLM).
Повторы, structured output и учёт токенов — в OpenAICompatClient (гл. 07). Адаптер сохраняет прежнее
поведение гл. 12: без OPENAI_BASE_URL — RuntimeError (а не запрос к api.openai.com), модель — из NORMABIM_MODEL.

Переменные окружения: OPENAI_BASE_URL (например http://localhost:8000/v1), NORMABIM_MODEL, OPENAI_API_KEY
(для локальных серверов — любая строка).
"""
from __future__ import annotations

import os

from bimai.llm import OpenAICompatClient


class OpenAICompatLLM(OpenAICompatClient):
    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None):
        base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        if not base_url:
            raise RuntimeError("не задан OPENAI_BASE_URL (например http://localhost:8000/v1 для vLLM)")
        super().__init__(model or os.environ.get("NORMABIM_MODEL", "Qwen/Qwen3-8B"), base_url,
                         api_key or os.environ.get("OPENAI_API_KEY", "EMPTY"))
