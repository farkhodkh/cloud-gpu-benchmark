"""Приёмник уведомлений Alertmanager для лабы (вместо Slack/PagerDuty/почты, которые требуют аккаунтов).

    POST /alerts   — webhook Alertmanager (формат version 4): {"status", "receiver", "alerts": [...]}
    GET  /alerts   — что пришло (для проверки в лабе)

В продакшене на месте этого сервиса — receiver Alertmanager: slack_configs, pagerduty_configs, email_configs,
webhook_configs (Telegram-бот, свой дежурный сервис).
"""
from __future__ import annotations

import json
import logging
import sys
import time

from fastapi import FastAPI, Request

app = FastAPI(title="alert sink")
received: list[dict] = []
log = logging.getLogger("alert-sink")
log.addHandler(logging.StreamHandler(sys.stdout))
log.setLevel(logging.INFO)


@app.post("/alerts")
async def alerts(request: Request):
    body = await request.json()
    for a in body.get("alerts", []):
        rec = {"at": time.strftime("%H:%M:%S"), "receiver": body.get("receiver"), "status": a.get("status"),
               "alertname": a.get("labels", {}).get("alertname"), "severity": a.get("labels", {}).get("severity"),
               "labels": a.get("labels", {}), "summary": a.get("annotations", {}).get("summary", "")}
        received.append(rec)
        log.info(json.dumps(rec, ensure_ascii=False))
    return {"ok": True}


@app.get("/alerts")
async def list_alerts():
    return received


@app.get("/healthz")
async def healthz():
    return {"ok": True}
