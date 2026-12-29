"""Микросервисы NormaBIM (гл. 14): FastAPI-приложения retrieval / parser / design, шлюз, метрики Prometheus.

    from bimai.services.app import create_app
    app = create_app(Settings(services=("retrieval",)))      # или SERVICES=retrieval uvicorn bimai.services.app:app
"""
from .config import Settings

__all__ = ["Settings"]
