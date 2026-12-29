"""Реестр промптов (гл. 08): промпт — это файл с версией, а не строка в коде.

Структура:  bimai/prompts/templates/<id>/<version>.j2
Файл:       YAML front matter (id, version, model, params, changelog, description) + тело Jinja2
            с блоками {% block system %} … {% endblock %} и {% block user %} … {% endblock %}.

    reg = get_registry()
    p = reg.get("norms_qa")                 # последняя версия (или закреплённая через pin / prompts.lock.yaml)
    p = reg.get("norms_qa", "1.0.0")        # точная версия
    r = p.render(question=..., context=blocks)
    r.messages, r.hash, r.params            # hash = sha256 файла: в логах видно, каким промптом получен ответ
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from jinja2 import Environment, StrictUndefined

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
_FRONT = re.compile(r"^---\n(.*?)\n---\n", re.S)
_ENV = Environment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=False,
                   autoescape=False)


def _semver(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v))


@dataclass
class RenderedPrompt:
    messages: list[dict[str, str]]
    id: str
    version: str
    hash: str
    params: dict[str, Any]

    @property
    def ref(self) -> str:
        return f"{self.id}@{self.version}#{self.hash}"


@dataclass
class PromptTemplate:
    id: str
    version: str
    body: str
    path: Path
    model: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    changelog: list[str] = field(default_factory=list)
    description: str = ""
    raw: str = ""

    @property
    def hash(self) -> str:
        return hashlib.sha256(self.raw.encode("utf-8")).hexdigest()[:12]

    @property
    def ref(self) -> str:
        return f"{self.id}@{self.version}#{self.hash}"

    def render(self, **variables: Any) -> RenderedPrompt:
        tmpl = _ENV.from_string(self.body)
        msgs = []
        for role in ("system", "user"):
            if role in tmpl.blocks:
                text = "".join(tmpl.blocks[role](tmpl.new_context(variables))).strip()
                if text:
                    msgs.append({"role": role, "content": text})
        if not msgs:
            raise ValueError(f"{self.ref}: в шаблоне нет блоков system/user")
        return RenderedPrompt(msgs, self.id, self.version, self.hash, dict(self.params))


def load_template(path: Path) -> PromptTemplate:
    raw = path.read_text(encoding="utf-8")
    m = _FRONT.match(raw)
    if not m:
        raise ValueError(f"{path}: нет YAML front matter")
    meta = yaml.safe_load(m.group(1)) or {}
    for key in ("id", "version"):
        if key not in meta:
            raise ValueError(f"{path}: в front matter нет поля {key!r}")
    if str(meta["version"]) != path.stem:
        raise ValueError(f"{path}: version {meta['version']} не совпадает с именем файла")
    return PromptTemplate(id=meta["id"], version=str(meta["version"]), body=raw[m.end():], path=path,
                          model=meta.get("model", ""), params=meta.get("params") or {},
                          changelog=meta.get("changelog") or [], description=meta.get("description", ""), raw=raw)


class PromptRegistry:
    def __init__(self, root: Path = TEMPLATES_DIR, pins: dict[str, str] | None = None):
        self.root = Path(root)
        self.pins: dict[str, str] = dict(pins or {})
        self._cache: dict[tuple[str, str], PromptTemplate] = {}
        lock = self.root.parent / "prompts.lock.yaml"
        if pins is None and lock.exists():
            self.pins = {k: str(v) for k, v in (yaml.safe_load(lock.read_text(encoding="utf-8")) or {}).items()}

    def ids(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if p.is_dir())

    def versions(self, prompt_id: str) -> list[str]:
        files = (self.root / prompt_id).glob("*.j2")
        return sorted((f.stem for f in files), key=_semver)

    def get(self, prompt_id: str, version: str | None = None) -> PromptTemplate:
        vs = self.versions(prompt_id)
        if not vs:
            raise KeyError(f"промпт {prompt_id!r} не найден в {self.root}")
        version = version or self.pins.get(prompt_id) or vs[-1]
        if version not in vs:
            raise KeyError(f"{prompt_id}: нет версии {version}; есть {vs}")
        key = (prompt_id, version)
        if key not in self._cache:
            self._cache[key] = load_template(self.root / prompt_id / f"{version}.j2")
        return self._cache[key]

    def pin(self, prompt_id: str, version: str) -> None:
        self.get(prompt_id, version)          # проверка, что версия существует
        self.pins[prompt_id] = version

    def render(self, prompt_id: str, version: str | None = None, **variables: Any) -> RenderedPrompt:
        return self.get(prompt_id, version).render(**variables)

    def table(self) -> list[dict[str, Any]]:
        rows = []
        for pid in self.ids():
            for v in self.versions(pid):
                t = self.get(pid, v)
                rows.append({"id": pid, "version": v, "hash": t.hash, "model": t.model,
                             "pinned": self.pins.get(pid) == v, "changelog": t.changelog[-1] if t.changelog else ""})
        return rows


@lru_cache(maxsize=1)
def get_registry() -> PromptRegistry:
    return PromptRegistry()
