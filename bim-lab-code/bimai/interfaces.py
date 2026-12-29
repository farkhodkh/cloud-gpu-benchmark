"""Интерфейсы между модулями. Реализации взаимозаменяемы: локальная модель ↔ API,
FAISS ↔ Qdrant, Mock-BIM ↔ Revit. Код верхних уровней зависит только от этих протоколов."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, TypeVar, runtime_checkable

import numpy as np
from pydantic import BaseModel

from .schemas import BIMCommand, Chunk, Hit

T = TypeVar("T", bound=BaseModel)


@runtime_checkable
class Embedder(Protocol):
    """Текст → вектор (гл. 04). Векторы нормированы, косинус = скалярное произведение."""

    dim: int

    def encode(self, texts: list[str], kind: Literal["query", "passage"]) -> np.ndarray: ...


@runtime_checkable
class VectorStore(Protocol):
    """Хранилище векторов (гл. 05): FAISS, Qdrant, Weaviate, Pinecone, pgvector."""

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...

    def search(self, query_vector: np.ndarray, k: int, where: dict[str, Any] | None = None) -> list[Hit]: ...


@runtime_checkable
class Retriever(Protocol):
    """Поиск по корпусу норм (гл. 06): запрос → лучшие фрагменты."""

    def retrieve(self, query: str, k: int = 5, where: dict[str, Any] | None = None) -> list[Hit]: ...


@dataclass
class LLMResult:
    text: str
    parsed: BaseModel | None = None          # заполнено, если запрошена схема
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    model: str = ""


@runtime_checkable
class LLMClient(Protocol):
    """Единый клиент LLM (гл. 07): vLLM / TensorRT-LLM / Ollama / llama.cpp / NIM (всё OpenAI-совместимое),
    Claude API, локальный transformers, детерминированная заглушка для тестов."""

    model: str

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        schema: type[BaseModel] | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResult: ...


@dataclass
class BIMResult:
    command_id: str
    ok: bool
    element_id: str | None = None           # id элемента в BIM-движке (в Revit — ElementId)
    message: str = ""


@runtime_checkable
class BIMBackend(Protocol):
    """Исполнитель BIM-команд (гл. 13). Шаг 1: MockBackend. Шаг 2: Revit-адаптер."""

    name: str

    def begin(self, project_name: str) -> None: ...

    def apply(self, command: BIMCommand) -> BIMResult: ...

    def commit(self) -> dict[str, Any]: ...
