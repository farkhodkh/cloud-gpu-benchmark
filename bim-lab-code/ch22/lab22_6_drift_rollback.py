# ch22/lab22_6_drift_rollback.py
"""Лаба 22.6. Дрейф, алерты и откат: офлайн-отчёт дрейфа (PSI, KS, MMD, доменный классификатор) → промоушен
@challenger → «письма заказчиков» в трафике → алерты Prometheus → Alertmanager → приёмник → откат алиаса и выкатка
v1 → алерт точности снят, алерт дрейфа остаётся (нужны данные) → воспроизводимость из чистого клона.

Нужен запущенный стек лабы 22.5.
  python ch22/lab22_6_drift_rollback.py           # ~8–10 мин
  python ch22/lab22_6_drift_rollback.py --down    # в конце остановить стек (как lab22_5_stack.py --down)
"""
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BL, MLFLOW_URI, RUNS, sh, start_mlflow, stop_mlflow
from lab22_5_stack import SVC, down, promql, show_prom, test_rows

SINK = "http://127.0.0.1:8096"
AM = "http://127.0.0.1:9093"


def step(t: str) -> None:
    print(f"\n== {t} ==")


def offline_report() -> None:
    from mlops.drift import (
        FEATURES,
        domain_auc,
        ks_table,
        mmd_test,
        psi_table,
        shift_traffic,
        text_features,
    )

    rows = [json.loads(x) for x in (BL / "bimai/data/intents/intents.jsonl").read_text(encoding="utf-8").splitlines()]
    train = [r["text"] for r in rows if r["split"] == "train"]
    test = [r["text"] for r in rows if r["split"] == "test"]
    ref = text_features(train)
    cases = {"test (норма)": test, "long (письмо)": shift_traffic(test, "long"),
             "translit": shift_traffic(test, "translit"), "terse": shift_traffic(test, "terse")}
    print(f"{'выборка':15} " + " ".join(f"{f[:11]:>11}" for f in FEATURES) + "   KS n_chars (p)     MMD² (p)   AUC домена")
    for name, cur in cases.items():
        x = text_features(cur)
        p = psi_table(ref, x)
        ks = ks_table(ref, x)["n_chars"]
        mmd = mmd_test(train, cur, n_perm=100)
        auc = domain_auc(train, cur)
        print(f"{name:15} " + " ".join(f"{p[f]:11.3f}" for f in FEATURES) +
              f"   {ks['stat']:.3f} ({ks['p']:.1e})  {mmd['mmd2']:.4f} ({mmd['p']:.3f})   {auc:.3f}")
    print("PSI: < 0.1 нет сдвига, 0.1–0.25 умеренный, > 0.25 значимый. AUC домена 0.5 — выборки неразличимы.")


class Traffic(threading.Thread):
    """Фоновый трафик: половина обычных запросов, половина — с преамбулой письма; обратная связь на каждый ответ."""

    def __init__(self, rows):
        super().__init__(daemon=True)
        from mlops.drift import shift_traffic

        self.rows = rows
        self.long = shift_traffic([r["text"] for r in rows], "long")
        self.stop = threading.Event()
        self.n = 0
        self.errors = 0
        self.ok: dict[str, list[int]] = {}

    def run(self):
        c = httpx.Client(base_url=SVC, timeout=10)
        i = 0
        while not self.stop.is_set():
            r = self.rows[i % len(self.rows)]
            text = self.long[i % len(self.rows)] if i % 2 else r["text"]
            try:
                resp = c.post("/classify", json={"text": text})
                if resp.status_code != 200:              # ошибка во время выкатки — считаем, не падаем
                    self.errors += 1
                    i += 1
                    continue
                out = resp.json()
                c.post("/feedback", json={"request_id": out["request_id"], "true_intent": r["intent"]})
                s = self.ok.setdefault(out["model_version"], [0, 0])
                s[0] += 1
                s[1] += out["intent"] == r["intent"]
                self.n += 1
            except httpx.HTTPError:
                time.sleep(0.2)
            i += 1
            time.sleep(0.02)

    def snapshot(self) -> str:
        return (", ".join(f"v{v}: {k} запр., acc {ok / k:.3f}" for v, (k, ok) in sorted(self.ok.items()))
                + f"; ошибок HTTP: {self.errors}")


def sink() -> list[dict]:
    return httpx.get(f"{SINK}/alerts", timeout=5).json()


def wait_alert(name: str, status: str, timeout: float, t0: float, seen: int) -> dict:
    while time.time() - t0 < timeout:
        for a in sink()[seen:]:
            if a["alertname"] == name and a["status"] == status:
                return a
        time.sleep(3)
    raise TimeoutError(f"{name} {status}: не дождались за {timeout:.0f} с")


def firing() -> list[str]:
    return sorted(f"{r['metric']['alertname']}({r['metric'].get('model_version') or r['metric'].get('feature', '')})"
                  for r in promql('ALERTS{alertstate="firing"}'))


def main() -> None:
    os.chdir(BL)
    sys.path.insert(0, str(BL))                          # mlops.* из bim-lab-code
    if "--down" in sys.argv:
        down()
        return
    os.environ["MLFLOW_TRACKING_URI"] = MLFLOW_URI
    try:
        httpx.get(f"{SVC}/healthz", timeout=3)
    except httpx.HTTPError:
        sys.exit("стек не запущен: python ch22/lab22_5_stack.py")

    step("1. Офлайн-отчёт дрейфа: train против четырёх «потоков»")
    offline_report()

    step("2. Промоушен: @champion → v2 (max_length 24; барьер пройден, офлайн-F1 выше), канарейка снята")
    srv = start_mlflow()
    try:
        from mlops.tracking import set_alias, show

        set_alias(2, "champion")
        print(show())
        sh("python -m mlops.deploy --serving runs/ch22/serving", cwd=BL, extra_env={"MLFLOW_TRACKING_URI": MLFLOW_URI},
           tail=6)
        print("  /version:", httpx.get(f"{SVC}/version").json()["routing"])
        seen = len(sink())

        step("3. Трафик меняется: половина запросов приходит письмами («Добрый день! … Вопрос такой: …»)")
        tr = Traffic(test_rows())
        tr.start()
        t0 = time.time()
        a1 = wait_alert("IntentInputDriftHigh", "firing", 240, t0, seen)
        print(f"  +{time.time() - t0:3.0f} с  приёмник: {a1['status']:8} {a1['alertname']} [{a1['severity']}] "
              f"→ {a1['receiver']}: {a1['summary']}")
        a2 = wait_alert("IntentOnlineAccuracyLow", "firing", 240, t0, seen)
        print(f"  +{time.time() - t0:3.0f} с  приёмник: {a2['status']:8} {a2['alertname']} [{a2['severity']}] "
              f"→ {a2['receiver']}: {a2['summary']}")
        print("  трафик:", tr.snapshot())
        print("  ALERTS firing:", firing())
        show_prom("intent:online_accuracy:ratio_rate1m")
        show_prom("max by (feature) (intent_input_drift_psi)", "feature")
        am = httpx.get(f"{AM}/api/v2/alerts", timeout=5).json()
        print("  Alertmanager: " + "; ".join(f"{a['labels']['alertname']} → {[r['name'] for r in a['receivers']]}"
                                             for a in am))

        step("4. Откат: @champion → v1 (одна команда реестра + выкатка; образ и код не меняются)")
        t_rb = time.time()
        set_alias(1, "champion")
        sh("python -m mlops.deploy --serving runs/ch22/serving", cwd=BL, extra_env={"MLFLOW_TRACKING_URI": MLFLOW_URI},
           tail=6)
        print(f"  откат выполнен за {time.time() - t_rb:.1f} с; /version:", httpx.get(f"{SVC}/version").json()["routing"])
        served = httpx.post(f"{SVC}/classify", json={"text": "Что входит в раздел АР?"}).json()["model_version"]
        print(f"  контрольный запрос обслужила версия {served}")
        assert served == "1"
        tr.ok.clear()
        a3 = wait_alert("IntentOnlineAccuracyLow", "resolved", 300, time.time(), len(sink()))
        print(f"  +{time.time() - t_rb:3.0f} с  приёмник: {a3['status']:8} {a3['alertname']} (v{a3['labels'].get('model_version')})")
        time.sleep(10)
        print("  трафик после отката:", tr.snapshot())
        show_prom("intent:online_accuracy:ratio_rate1m")
        print("  ALERTS firing:", firing(), "← дрейф входа остался: модель надо учить на письмах (данные v3)")
        tr.stop.set()
        tr.join(5)
        print(show())
    finally:
        stop_mlflow(srv)

    step("5. Журнал приёмника алертов (то, что ушло бы в Slack/PagerDuty)")
    for a in sink()[seen:]:
        print(f"  {a['at']} {a['status']:8} {a['alertname']:24} {a['receiver']:8} {a['summary']}")

    os.environ.pop("MLFLOW_TRACKING_URI", None)        # сервер остановлен: шаги DVC работают без MLflow
    step("6. Воспроизводимость: чистый клон → dvc pull → dvc repro --force → те же метрики")
    clone = RUNS / "clone-repro"
    shutil.rmtree(clone, ignore_errors=True)
    sh("dvc push", cwd=RUNS / "repo", tail=2)          # после отката коммита v1-артефакты должны быть и в удалённом хранилище
    sh(f"git clone -q repo {clone.name} && cd {clone.name} && git log --oneline | head -1", cwd=RUNS, tail=2)
    sh("dvc pull -q && dvc status", cwd=clone, tail=3)
    sh("dvc repro --force", cwd=clone, grep=("prepare:", "train:", "evaluate:", "export:"), tail=6)
    sh("git diff --stat -- reports/ dvc.lock; dvc metrics diff --md | grep -E 'macro_f1|ece|hand' || "
       "echo 'метрики совпали с закоммиченными'", cwd=clone, tail=12)
    a = json.loads((RUNS / "repo/reports/eval.json").read_text())["test"]
    b = json.loads((clone / "reports/eval.json").read_text())["test"]
    print(f"  macro-F1: репозиторий {a['macro_f1']} | чистый клон {b['macro_f1']}; ECE {a['ece']} | {b['ece']}")
    sh("shasum -a 256 runs/ch22/dvc/prepared/intents.parquet ../repo/runs/ch22/dvc/prepared/intents.parquet "
       "runs/ch22/dvc/onnx/model.onnx ../repo/runs/ch22/dvc/onnx/model.onnx", cwd=clone, tail=4)
    shutil.rmtree(clone, ignore_errors=True)
    print("\nСтек ещё запущен. Остановить: python ch22/lab22_6_drift_rollback.py --down")


if __name__ == "__main__":
    main()
