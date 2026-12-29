# syntax=docker/dockerfile:1
# Лёгкий шлюз перед Triton: без torch и моделей — только клиент Triton и FastAPI (гл. 20).
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .
USER nobody
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
