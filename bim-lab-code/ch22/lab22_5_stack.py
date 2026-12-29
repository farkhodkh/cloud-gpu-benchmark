# ch22/lab22_5_stack.py
"""Лаба 22.5. Стенд эксплуатации: образ сервиса (multi-stage, non-root, SBOM) → Docker Compose (Triton CPU + сервис
+ Prometheus + Alertmanager + Grafana + OTel Collector + Jaeger) → выкатка @champion из реестра MLflow → трафик →
PromQL, панель Grafana, трасса Jaeger, JSON-логи → канарейка 20 % на @challenger.

Нужны лабы 22.1–22.2 (реестр MLflow в runs/ch22/mlflow). Стек остаётся запущенным для лабы 22.6.
  python ch22/lab22_5_stack.py          # ~6–10 мин (первый раз дольше: скачивание jaeger, alertmanager, python:3.12-slim)
  python ch22/lab22_5_stack.py --down   # остановить стек и удалить его тома и сеть
"""
import json
import os
import random
import secrets
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BL, MLFLOW_URI, RUNS, sh, start_mlflow, stop_mlflow, wait_http

STACK_ENV = RUNS / "stack.env"          # пароль Grafana: файл 600 вне git, на экран не печатается
DC = f"docker compose -f mlops/stack/compose.yaml --env-file {STACK_ENV.relative_to(BL)}"
SERVING = RUNS / "serving"
SVC = "http://127.0.0.1:8095"
PROM = "http://127.0.0.1:9095"


def step(t: str) -> None:
    print(f"\n== {t} ==")


def ensure_env() -> None:
    if not STACK_ENV.exists():
        STACK_ENV.parent.mkdir(parents=True, exist_ok=True)
        STACK_ENV.write_text(f"GRAFANA_ADMIN_PASSWORD={secrets.token_urlsafe(18)}\nIMAGE_TAG=dev\n", encoding="utf-8")
        STACK_ENV.chmod(0o600)
    print(f"пароль Grafana: {STACK_ENV.relative_to(BL)} (права 600, в git не попадает: runs/ в .gitignore)")


def test_rows() -> list[dict]:
    rows = [json.loads(x) for x in (BL / "bimai/data/intents/intents.jsonl").read_text(encoding="utf-8").splitlines()]
    test = [r for r in rows if r["split"] == "test"]
    random.Random(22).shuffle(test)          # в файле test упорядочен по источнику; живой трафик перемешан
    return test


def traffic(rows: list[dict], n: int, feedback: bool = True, texts=None) -> dict:
    """Запросы + обратная связь (истинная метка). Возвращает статистику по версиям."""
    c = httpx.Client(base_url=SVC, timeout=10)
    stat: dict[str, list[int]] = {}
    t0 = time.time()
    for i in range(n):
        r = rows[i % len(rows)]
        out = c.post("/classify", json={"text": texts[i % len(texts)] if texts else r["text"]}).json()
        ok = out["intent"] == r["intent"]
        s = stat.setdefault(out["model_version"], [0, 0])
        s[0] += 1
        s[1] += ok
        if feedback:
            c.post("/feedback", json={"request_id": out["request_id"], "true_intent": r["intent"]})
    dt = time.time() - t0
    print(f"  {n} запросов за {dt:.1f} с ({n / dt:.0f} RPS, последовательно)")
    for v, (k, ok) in sorted(stat.items()):
        print(f"  версия {v}: {k} запросов, accuracy {ok / k:.3f}")
    return stat


def promql(q: str) -> list:
    return httpx.get(f"{PROM}/api/v1/query", params={"query": q}, timeout=10).json()["data"]["result"]


def show_prom(q: str, label: str = "model_version") -> None:
    res = promql(q)
    vals = ", ".join(f"{r['metric'].get(label, '·')}={float(r['value'][1]):.4g}" for r in res) or "нет данных"
    print(f"  {q:44} → {vals}")


def down() -> None:
    sh(f"{DC} down -v --remove-orphans", cwd=BL, check=False, tail=6)


def main() -> None:
    os.chdir(BL)
    if "--down" in sys.argv:
        down()
        return
    if not (RUNS / "mlflow/mlflow.db").exists():
        sys.exit("сначала лабы 22.1–22.2 (реестр MLflow)")
    ensure_env()
    git_sha = sh("git -C runs/ch22/repo rev-parse --short HEAD", cwd=BL, show=False).stdout.strip()

    step("1. Образ сервиса: многостадийная сборка, без весов модели, пользователь nobody")
    sh(f"docker build -q -f mlops/service/Dockerfile -t normabim-intent:dev --build-arg GIT_SHA={git_sha} "
       "--build-arg IMAGE_TAG=dev mlops", cwd=BL, tail=3)
    sh("docker image inspect normabim-intent:dev --format "
       "'размер {{.Size}} Б; user={{.Config.User}}; revision={{index .Config.Labels \"org.opencontainers.image.revision\"}}'",
       cwd=BL)
    sh("docker run --rm --entrypoint sh normabim-intent:dev -c 'id; ls /app/mlops; "
       "python -c \"import onnxruntime,tokenizers,fastapi;print(onnxruntime.__version__,tokenizers.__version__,fastapi.__version__)\"'",
       cwd=BL)

    step("2. SBOM (спецификация состава образа, SPDX) — так же, как sbom: true в release.yml")
    # экспортёр tar отдаёт файловую систему образа + sbom.spdx.json (аттестация BuildKit); берём из потока только SBOM
    sbom = RUNS / "sbom.spdx.json"
    sh(f"docker buildx build -q --sbom=true -f mlops/service/Dockerfile -o type=tar,dest=- mlops "
       f"| tar -xOf - sbom.spdx.json > {sbom.relative_to(BL)} && ls -la {sbom.relative_to(BL)} | awk '{{print $5, $9}}'",
       cwd=BL, tail=4)
    pk = json.loads(sbom.read_text()).get("predicate", {}).get("packages", [])
    names = {p["name"]: p.get("versionInfo") for p in pk}
    print(f"  пакетов в SBOM: {len(pk)}; например: " +
          ", ".join(f"{k} {names[k]}" for k in ("onnxruntime", "fastapi", "numpy", "openssl", "python") if k in names))

    step("3. Стек: docker compose up --wait")
    (SERVING / "triton_repo").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sh(f"{DC} up -d --wait --quiet-pull", cwd=BL, tail=14)
    print(f"  стек поднят за {time.time() - t0:.0f} с")
    sh(f"{DC} ps --format 'table {{{{.Service}}}}\t{{{{.Status}}}}\t{{{{.Ports}}}}'", cwd=BL, tail=12)

    step("4. Выкатка @champion из реестра MLflow: пакет → Triton (explicit load) → routing.json")
    srv = start_mlflow()
    try:
        sh("python -m mlops.deploy --serving runs/ch22/serving", cwd=BL, extra_env={"MLFLOW_TRACKING_URI": MLFLOW_URI},
           tail=8)
    finally:
        stop_mlflow(srv)
    sh("python -m mlops.deploy --serving runs/ch22/serving --status", cwd=BL)
    wait_http(f"{SVC}/readyz", timeout=60)
    print("  /readyz:", httpx.get(f"{SVC}/readyz").json())
    print("  /version:", httpx.get(f"{SVC}/version").json())

    step("5. Трафик: тестовая выборка ×2 + обратная связь (истинная метка — как подтверждение инженера)")
    rows = test_rows()
    traffic(rows, 2 * len(rows))
    print("  ждём 2 цикла опроса Prometheus (5 с) и правила записи…")
    time.sleep(25)

    step("6. Prometheus: цели и правила записи (PromQL)")
    for r in promql("up"):
        print(f"  up{{job={r['metric']['job']}}} = {r['value'][1]}")
    for q in ("intent:requests:rate1m", "intent:online_accuracy:ratio_rate1m", "intent:low_confidence:ratio_rate1m",
              "intent:latency_p95:rate1m", "triton:compute_ms:avg1m"):
        show_prom(q, "route" if "latency" in q else "version" if q.startswith("triton") else "model_version")
    show_prom("intent_input_drift_psi", "feature")

    step("7. Grafana: панель из provisioning, запрос через API источника данных")
    wait_http("http://127.0.0.1:3005/api/health", timeout=60)
    g = httpx.Client(base_url="http://127.0.0.1:3005", timeout=10)        # анонимный Viewer — без пароля
    print("  health:", g.get("/api/health").json())
    for d in g.get("/api/search", params={"query": "NormaBIM", "type": "dash-db"}).json():
        print(f"  панель: {d['title']} (uid {d['uid']}) → http://127.0.0.1:3005{d['url']}")
    dash = g.get("/api/dashboards/uid/normabim-mlops").json()["dashboard"]
    print(f"  панелей: {len(dash['panels'])}: " + "; ".join(p["title"] for p in dash["panels"][:6]) + " …")
    body = {"queries": [{"refId": "A", "datasource": {"uid": "prom"}, "expr": "sum(intent:requests:rate1m)",
                         "instant": True}], "from": "now-5m", "to": "now"}
    fr = g.post("/api/ds/query", json=body).json()["results"]["A"]["frames"][0]
    print(f"  /api/ds/query sum(intent:requests:rate1m) = {fr['data']['values'][-1][-1]:.3f} запросов/с")

    step("8. Трасса запроса в Jaeger: FastAPI → tokenize → backend.infer (HTTP к Triton)")
    c = httpx.Client(base_url=SVC, timeout=10)
    out = c.post("/classify", json={"text": "Спроектируй трёхэтажную школу на 300 мест в Казани"},
                 headers={"x-request-id": "trace-demo"}).json()
    print("  ответ:", out)
    time.sleep(6)                                                          # batch 2 с в Collector + экспорт
    # Jaeger v2: HTTP API v3 (ответ — OTLP JSON: resourceSpans → scopeSpans → spans)
    now = time.time()
    iso = lambda t: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))  # noqa: E731
    res = httpx.get("http://127.0.0.1:16686/api/v3/traces", timeout=10, params={
        "query.service_name": "normabim-intent", "query.operation_name": "POST /classify",
        "query.start_time_min": iso(now - 120), "query.start_time_max": iso(now + 5), "query.num_traces": 50}).json()
    spans = [(sc["scope"].get("name", ""), sp) for rs in res["result"]["resourceSpans"]
             for sc in rs["scopeSpans"] for sp in sc["spans"]]
    attr = lambda sp, k: next((list(a["value"].values())[0] for a in sp.get("attributes", [])  # noqa: E731
                               if a["key"] == k), None)
    tid = next(sp["traceId"] for _, sp in spans if attr(sp, "http.route") == "/classify"
               and max(int(x["startTimeUnixNano"]) for _, x in spans) - int(sp["startTimeUnixNano"]) < 5e9)
    mine = sorted((sp for _, sp in spans if sp["traceId"] == tid), key=lambda x: int(x["startTimeUnixNano"]))
    t0n = int(mine[0]["startTimeUnixNano"])
    print(f"  трасса {tid}: {len(mine)} спанов (служебные ASGI «http receive/send» скрыты)")
    for sp in mine:
        if sp["name"].endswith(("http receive", "http send")):
            continue
        tags = {k: attr(sp, k) for k in ("http.status_code", "model_version", "seq_len", "max_length", "backend")
                if attr(sp, k) is not None}
        st, en = int(sp["startTimeUnixNano"]), int(sp["endTimeUnixNano"])
        print(f"   +{(st - t0n) / 1e6:6.2f} мс  {(en - st) / 1e6:6.2f} мс  {sp['name']:16} {tags}")
    print(f"  UI: http://127.0.0.1:16686/trace/{tid}")

    step("9. Логи: JSON с trace_id — ищутся по полю и связываются с трассой")
    sh(f"{DC} logs intent --no-log-prefix --tail 200 | grep '\"classified\"' | tail -2", cwd=BL)

    step("10. Конфиг Collector проверен самим Collector")
    sh("docker run --rm -v \"$PWD/mlops/stack/otel/collector.yaml:/c.yaml:ro\" "
       "otel/opentelemetry-collector-contrib:0.164.0 validate --config=/c.yaml && echo 'collector config: OK'", cwd=BL)
    sh("docker run --rm --entrypoint promtool -v \"$PWD/mlops/stack/prometheus:/p:ro\" prom/prometheus:v3.15.1 "
       "check rules /p/rules.yml", cwd=BL, tail=4)
    sh("docker run --rm --entrypoint amtool -v \"$PWD/mlops/stack/alertmanager:/a:ro\" prom/alertmanager:v0.35.1 "
       "check-config /a/alertmanager.yml", cwd=BL, tail=8)

    step("11. Канарейка: 20 % трафика на @challenger (v2), без рестарта сервиса")
    srv = start_mlflow()
    try:
        sh("python -m mlops.deploy --serving runs/ch22/serving --canary-weight 0.2", cwd=BL,
           extra_env={"MLFLOW_TRACKING_URI": MLFLOW_URI}, tail=8)
    finally:
        stop_mlflow(srv)
    sh("python -m mlops.deploy --serving runs/ch22/serving --status", cwd=BL)
    random.seed(22)
    traffic(rows, len(rows))
    time.sleep(12)
    show_prom('sum by (model_version) (rate(intent_requests_total[1m]))')
    show_prom('sum by (model_version) (rate(intent_feedback_total{outcome="correct"}[2m])) / '
              'sum by (model_version) (rate(intent_feedback_total[2m]))')
    print("\nСтек оставлен запущенным для лабы 22.6. Остановить: python ch22/lab22_5_stack.py --down")
    print("Grafana http://127.0.0.1:3005/d/normabim-mlops · Prometheus http://127.0.0.1:9095 · "
          "Jaeger http://127.0.0.1:16686 · Alertmanager http://127.0.0.1:9093")


if __name__ == "__main__":
    main()
