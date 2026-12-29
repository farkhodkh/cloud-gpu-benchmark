# ch14/lab14_2_compose_smoke.py
"""Лаба 14.2. Проверка стека docker compose (профиль cpu): шлюз, готовность сервисов, поиск E5-ONNX + Qdrant,
задание проектирования, файлы, метрики. Сначала поднимите стек:

  docker compose -f docker/compose.yaml --profile cpu up -d --build
  python ch14/lab14_2_compose_smoke.py
"""
import json
import subprocess
import time
from pathlib import Path

import httpx

GW = "http://127.0.0.1:8080"
OUT = Path(__file__).resolve().parents[1] / "runs/ch14"
OUT.mkdir(parents=True, exist_ok=True)


def sh(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def main() -> None:
    print(sh("docker compose -f docker/compose.yaml --profile cpu ps --format 'table {{.Service}}\t{{.Status}}'"))
    size = sh("docker image inspect normabim-api:cpu --format '{{.Size}}'")
    print(f"\nобраз normabim-api:cpu: {int(size) / 1e6:.0f} МБ (без torch; модель E5 смонтирована томом)")

    t0 = time.perf_counter()
    while True:
        r = httpx.get(GW + "/readyz", timeout=5)
        if r.status_code == 200:
            break
        if time.perf_counter() - t0 > 180:
            raise SystemExit(f"стек не готов: {r.text}")
        time.sleep(2)
    print(f"шлюз готов: {r.json()['upstreams']}")
    rr = json.loads(sh("docker compose -f docker/compose.yaml exec -T retrieval python -c "
                       "\"import urllib.request;print(urllib.request.urlopen('http://127.0.0.1:8000/readyz').read().decode())\""))
    print(f"retrieval: ретривер {rr['retriever']}, LLM {rr['llm']}, загрузка {rr['load_seconds']} с")

    q = httpx.get("http://127.0.0.1:6333/collections/norms").json()["result"]
    print(f"Qdrant: коллекция norms, точек {q['points_count']}, статус {q['status']}")
    r = httpx.post(GW + "/search", json={"query": "снеговой район и глубина промерзания Новосибирск", "k": 3}).json()
    print(f"\n/search ({r['retriever']}, {r['took_ms']} мс):", [f"{h['chunk']['doc_id']} п. {h['chunk']['clause_ids'][0]}"
                                                            for h in r["hits"]])
    a = httpx.post(GW + "/answer", json={"question": "Какая минимальная толщина монолитной плиты перекрытия?"}).json()
    print("/answer:", a["outcome"], "|", a["answer"][:120])

    job = httpx.post(GW + "/jobs", json={"text": "Офисное здание 5 этажей в Новосибирске, 30×18 м, "
                                                 "монолитный каркас, суглинок"}).json()
    t0 = time.perf_counter()
    while job["status"] in ("queued", "running"):
        time.sleep(0.2)
        job = httpx.get(f"{GW}/jobs/{job['job_id']}").json()
    kf = job["key_facts"]
    print(f"\nзадание {job['job_id']}: {job['status']} за {time.perf_counter() - t0:.1f} с; снег {kf['snow_district']}, "
          f"ветер {kf['wind_district']}, промерзание {kf['frost_depth_m']} м, фундамент {kf['foundation_types']}, "
          f"p/R {kf['max_utilization']}, смета {kf['estimate_total_rub'] / 1e6:.1f} млн ₽")
    note = httpx.get(f"{GW}/jobs/{job['job_id']}/files/explanatory_note.md").text
    (OUT / "compose_explanatory_note.md").write_text(note, encoding="utf-8")
    print(f"пояснительная записка: {len(note.splitlines())} строк → runs/ch14/compose_explanatory_note.md")
    print("файлы задания в томе jobs:", sh(f"docker compose -f docker/compose.yaml exec -T design ls /data/jobs/{job['job_id']}")
          .replace("\n", " "))

    m = sh("docker compose -f docker/compose.yaml exec -T design python -c "
           "\"import urllib.request;print(urllib.request.urlopen('http://127.0.0.1:8000/metrics').read().decode())\"")
    print("\nметрики design:")
    for ln in m.splitlines():
        if ln.startswith(("normabim_jobs_total{", "normabim_jobs_queued ", "normabim_job_duration_seconds_count")):
            print("  " + ln)
    logs = sh("docker compose -f docker/compose.yaml logs --no-log-prefix design | grep '\"job finished\"' | tail -1")
    print("строка лога design (JSON):", logs)


if __name__ == "__main__":
    main()
