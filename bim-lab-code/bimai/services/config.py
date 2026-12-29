"""Настройки сервисов из переменных окружения (принцип 12-factor: конфигурация — в окружении, не в коде).

Один и тот же образ запускается как retrieval, parser, design или gateway, с FakeLLM на ноутбуке или с vLLM
в кластере: меняются только переменные. Секреты (OPENAI_API_KEY, HF_TOKEN) приходят из Secret/.env и
никогда не попадают в образ, логи и ответы API.

| переменная        | по умолчанию | смысл                                                                |
|-------------------|--------------|----------------------------------------------------------------------|
| SERVICES          | all          | какие роутеры включить: retrieval,parser,design или all              |
| LLM_BACKEND       | fake         | fake (извлекающая заглушка) / hf (transformers) / openai (vLLM и др.) |
| OPENAI_BASE_URL   | —            | адрес OpenAI-совместимого сервера, например http://vllm:8000/v1      |
| LLM_MODEL         | Qwen/Qwen3-0.6B | имя модели на сервере (как в `vllm serve <model>`)                |
| RETRIEVER         | bm25         | bm25 / hybrid (E5 на torch + BM25) / hybrid-onnx (E5 в ONNX + BM25)   |
| ONNX_MODEL_PATH   | —            | путь к e5-small.int8.onnx (рядом tokenizer.json) для hybrid-onnx     |
| QDRANT_URL        | —            | сервер Qdrant; пусто — векторы в памяти процесса                      |
| JOBS_DIR          | runs/jobs    | куда design-сервис пишет артефакты заданий                           |
| DESIGN_WORKERS    | 2            | сколько заданий проектирования выполняется параллельно               |
| SPEC_MODE         | auto         | build_spec: auto / llm / fallback                                    |
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass(frozen=True)
class Settings:
    services: tuple[str, ...] = ("retrieval", "parser", "design")
    llm_backend: str = "fake"
    openai_base_url: str = ""
    llm_model: str = "Qwen/Qwen3-0.6B"
    retriever: str = "bm25"
    onnx_model_path: str = ""
    qdrant_url: str = ""
    jobs_dir: str = "runs/jobs"
    design_workers: int = 2
    spec_mode: str = "auto"
    service_name: str = "normabim"
    upstreams: dict[str, str] = field(default_factory=dict)     # для gateway: имя сервиса → базовый URL

    @classmethod
    def from_env(cls) -> "Settings":
        raw = _env("SERVICES", "all")
        services = ("retrieval", "parser", "design") if raw in ("", "all") else \
            tuple(s.strip() for s in raw.split(",") if s.strip())
        ups = {k: _env(f"{k.upper()}_URL") for k in ("retrieval", "parser", "design") if _env(f"{k.upper()}_URL")}
        return cls(services=services, llm_backend=_env("LLM_BACKEND", "fake"),
                   openai_base_url=_env("OPENAI_BASE_URL"), llm_model=_env("LLM_MODEL", "Qwen/Qwen3-0.6B"),
                   retriever=_env("RETRIEVER", "bm25"), onnx_model_path=_env("ONNX_MODEL_PATH"),
                   qdrant_url=_env("QDRANT_URL"), jobs_dir=_env("JOBS_DIR", "runs/jobs"),
                   design_workers=int(_env("DESIGN_WORKERS", "2")), spec_mode=_env("SPEC_MODE", "auto"),
                   service_name=_env("SERVICE_NAME", "normabim"), upstreams=ups)

    def public(self) -> dict:
        """Что можно показать в /readyz: без ключей и токенов."""
        return {"services": list(self.services), "llm_backend": self.llm_backend, "llm_model": self.llm_model,
                "retriever": self.retriever, "qdrant": bool(self.qdrant_url), "spec_mode": self.spec_mode}
