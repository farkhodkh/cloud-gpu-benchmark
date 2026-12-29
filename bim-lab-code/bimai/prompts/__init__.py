"""Управление промптами (гл. 08): шаблоны Jinja2 с версиями, реестр, few-shot, тесты, защита от инъекций."""
from .registry import PromptRegistry, PromptTemplate, RenderedPrompt, get_registry

__all__ = ["PromptRegistry", "PromptTemplate", "RenderedPrompt", "get_registry"]
