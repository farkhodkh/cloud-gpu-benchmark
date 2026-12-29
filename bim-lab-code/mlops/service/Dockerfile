# syntax=docker/dockerfile:1
# Образ сервиса намерений NormaBIM (гл. 22). Многостадийная сборка: компиляторы и кэш pip остаются в builder,
# в рантайм попадают только venv и код. Весов модели в образе НЕТ: пакеты версий монтируются в /serving
# (их кладёт mlops/deploy.py), поэтому смена модели не требует пересборки образа, а смена образа — переобучения.
#   docker build -f mlops/service/Dockerfile -t normabim-intent:dev mlops          (из корня bim-lab-code)
ARG PYTHON_IMAGE=python:3.12-slim

FROM ${PYTHON_IMAGE} AS builder
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
RUN python -m venv /opt/venv
COPY service/requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip /opt/venv/bin/pip install -r /tmp/requirements.txt

FROM ${PYTHON_IMAGE} AS runtime
ARG GIT_SHA=unknown
ARG IMAGE_TAG=dev
LABEL org.opencontainers.image.title="normabim-intent" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      org.opencontainers.image.version="${IMAGE_TAG}" \
      org.opencontainers.image.source="https://github.com/<you>/normabim"
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    SERVING_DIR=/serving BACKEND=triton IMAGE_TAG=${IMAGE_TAG}
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY __init__.py drift.py mlops/
COPY service/__init__.py service/app.py service/alert_sink.py mlops/service/
USER 65534:65534
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)"
CMD ["uvicorn", "mlops.service.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
