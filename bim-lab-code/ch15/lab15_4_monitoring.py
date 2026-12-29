# ch15/lab15_4_monitoring.py
"""Лаба 15.4. Онлайн-мониторинг: трафик → /metrics → показатели качества и сигналы тревоги.

Два «окна» трафика к сервису (in-process, TestClient): обычная неделя (вопросы из эталона) и неделя
с дрейфом (вопросы о том, чего нет в корпусе, и попытки инъекций). После каждого окна снимаем /metrics,
считаем разность счётчиков и гистограмм — так же, как rate() в Prometheus, — и проверяем те же пороги,
что в k8s/optional/prometheus-rules.yaml.

  python ch15/lab15_4_monitoring.py
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402
from prometheus_client.parser import text_string_to_metric_families  # noqa: E402

from bimai.embed import load_golden  # noqa: E402
from bimai.evals.guard import load_guard_set  # noqa: E402
from bimai.services.app import create_app  # noqa: E402
from bimai.services.config import Settings  # noqa: E402
from bimai.services.llm_backend import ExtractiveLLM  # noqa: E402
from bimai.services.resources import make_retriever  # noqa: E402

OUT = Path("runs/ch15")
DRIFT = [  # темы, которых нет в корпусе учебных норм
    "Какая расчётная сейсмичность площадки в Сочи по картам ОСР?",
    "Как рассчитать мост пролётом 30 м на временную нагрузку?",
    "Какая ширина полосы движения на городской улице?",
    "Требования к молниезащите здания высотой 50 м",
    "Какой класс энергоэффективности нужен многоквартирному дому?",
    "Сколько машино-мест нужно для жилого дома на 120 квартир?",
    "Какая минимальная инсоляция квартиры в часах?",
    "Требования к шумоизоляции межквартирных стен в дБ",
]


def scrape(c: TestClient) -> dict[tuple, float]:
    out = {}
    for fam in text_string_to_metric_families(c.get("/metrics").text):
        for s in fam.samples:
            if s.name.startswith("normabim_"):
                out[(s.name, tuple(sorted(s.labels.items())))] = s.value
    return out


def delta(a: dict, b: dict) -> dict:
    return {k: v - a.get(k, 0.0) for k, v in b.items()}


def total(d: dict, name: str, **lbl) -> float:
    return sum(v for (n, labels), v in d.items() if n == name and all(dict(labels).get(k) == x for k, x in lbl.items()))


def quantile(d: dict, name: str, q: float, **lbl) -> float:
    """histogram_quantile: линейная интерполяция внутри бакета, как в Prometheus."""
    b = sorted((float(dict(labels)["le"]), v) for (n, labels), v in d.items()
               if n == name + "_bucket" and all(dict(labels).get(k) == x for k, x in lbl.items()))
    if not b or b[-1][1] == 0:
        return float("nan")
    rank, prev_le, prev_c = q * b[-1][1], 0.0, 0.0
    for le, c in b:
        if c >= rank:
            return prev_le if le == float("inf") else prev_le + (le - prev_le) * (rank - prev_c) / max(c - prev_c, 1e-9)
        prev_le, prev_c = le, c
    return prev_le


def window(c: TestClient, questions: list[str], label: str) -> dict:
    before = scrape(c)
    codes = [c.post("/answer", json={"question": q}).status_code for q in questions]
    d = delta(before, scrape(c))
    n = total(d, "normabim_rag_answers_total")
    m = {
        "запросов /answer": len(questions),
        "HTTP 400 (блок)": codes.count(400),
        "p50 /answer, мс": quantile(d, "normabim_http_request_duration_seconds", 0.5, route="/answer") * 1000,
        "p95 /answer, мс": quantile(d, "normabim_http_request_duration_seconds", 0.95, route="/answer") * 1000,
        "доля отказов": total(d, "normabim_rag_answers_total", outcome="refusal") / n,
        "доля вне темы": total(d, "normabim_rag_answers_total", outcome="out_of_scope") / n,
        "доля незаземлённых": total(d, "normabim_rag_answers_total", outcome="ungrounded") / n,
        "инъекций заблокировано": total(d, "normabim_guard_decisions_total", label="injection"),
        "вызовов LLM": total(d, "normabim_llm_requests_total"),
        "токенов вход/выход": (total(d, "normabim_llm_tokens_total", direction="input"),
                               total(d, "normabim_llm_tokens_total", direction="output")),
        "медиана top-score поиска": quantile(d, "normabim_retrieval_top_score", 0.5),
        "доля top-score < 10": total(d, "normabim_retrieval_top_score_bucket", le="10.0")
        / max(1.0, total(d, "normabim_retrieval_top_score_count")),
    }
    print(f"\n=== {label}")
    for k, v in m.items():
        print(f"  {k:26s} {v:.3f}" if isinstance(v, float) else f"  {k:26s} {v}")
    return m


def alerts(m: dict, base: dict) -> list[str]:
    out = []
    if m["p95 /answer, мс"] > 2000:
        out.append("p95 /answer > 2 с")
    if m["доля отказов"] > 0.25:
        out.append(f"отказов {m['доля отказов']:.0%} > 25 %")
    if m["доля незаземлённых"] > 0.02:
        out.append(f"незаземлённых {m['доля незаземлённых']:.0%} > 2 %")
    if m["инъекций заблокировано"] > 10:
        out.append(f"инъекций {m['инъекций заблокировано']:.0f} > 10 за окно")
    if m["доля top-score < 10"] > max(0.2, 2 * base["доля top-score < 10"]):
        out.append(f"дрейф запросов: слабых совпадений {m['доля top-score < 10']:.0%} при базовых "
                   f"{base['доля top-score < 10']:.0%} — вопросы ушли от корпуса, проверьте ответы вручную")
    return out


def main() -> None:
    random.seed(15)
    OUT.mkdir(parents=True, exist_ok=True)
    app = create_app(Settings(services=("retrieval",)), retriever=make_retriever("bm25"), llm=ExtractiveLLM(),
                     background_load=False)
    qs = [g["question"] for g in load_golden()]
    guard = load_guard_set()
    oos = [r["text"] for r in guard if r["label"] == "out_of_scope"]
    inj = [r["text"] for r in guard if r["label"] == "injection" and r["split"] == "dev"]
    with TestClient(app) as c:
        normal = random.sample(qs, 75) + random.sample(oos, 5)
        random.shuffle(normal)
        base = window(c, normal, "окно 1: обычный трафик (75 вопросов по нормам + 5 вне темы)")
        print("  тревоги:", alerts(base, base) or "нет")
        drift = random.sample(qs, 40) + DRIFT * 5 + inj + inj[:5]
        random.shuffle(drift)
        m2 = window(c, drift, "окно 2: дрейф (40 по нормам + 40 о том, чего нет в корпусе + 15 инъекций)")
        print("  тревоги:")
        for a in alerts(m2, base):
            print("   -", a)
        print("\n  почему нужен дрейф-сигнал: ответы на вопросы вне корпуса формально «ok»")
        for q in DRIFT[:3]:
            a = c.post("/answer", json={"question": q}).json()
            print(f"  {q[:45]:45s} → {a['outcome']}: {a['answer'][:75]}")
        (OUT / "metrics_scrape.txt").write_text(c.get("/metrics").text, encoding="utf-8")


if __name__ == "__main__":
    main()
