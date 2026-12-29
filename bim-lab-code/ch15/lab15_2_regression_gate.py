# ch15/lab15_2_regression_gate.py
"""Лаба 15.2. Регрессионный барьер: текущая сборка против базовой линии (bimai/evals/baseline.json).

Прогоняем «чистую» сборку и три намеренные поломки. Барьер должен пропустить первую и остановить остальные.
В CI тот же код — шаг перед слиянием: код возврата 1 блокирует merge request.

  python ch15/lab15_2_regression_gate.py             # чистая сборка + 3 поломки
  python ch15/lab15_2_regression_gate.py --ci        # только текущая сборка, код возврата 0/1
"""
import sys
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.evals.gate import compare, format_gate, load_baseline  # noqa: E402
from bimai.evals.suite import SuiteConfig, flatten, run_suite  # noqa: E402

OUT = Path("runs/ch15")
FAST = ("calc", "retrieval", "rag", "spec", "e2e", "guard")   # без судьи и парсера — быстрее; их барьер «нет данных»


@contextmanager
def snow_table_bug():
    """«Опечатка» в таблице норм: IV снеговой район 2.0 → 1.5 кПа (как если бы скопировали строку III)."""
    from bimai.calc import norms_tables as T
    old = T.SNOW_SG_KPA["IV"]
    T.SNOW_SG_KPA["IV"] = 1.5
    try:
        yield
    finally:
        T.SNOW_SG_KPA["IV"] = old


@contextmanager
def nothing():
    yield


def check(title: str, cfg: SuiteConfig, ctx=nothing) -> bool:
    with ctx():
        rep = run_suite(cfg, log=lambda *_: None)
    res = compare(flatten(rep), load_baseline())
    failed = [r for r in res if not r.ok]
    print(f"\n=== {title}")
    if "--full" in sys.argv or not failed:
        print(format_gate(res))
    else:
        print(format_gate(failed))
    (OUT / f"gate_{title.split()[0].rstrip(":")}.txt").write_text(format_gate(res), encoding="utf-8")
    return not failed


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base = SuiteConfig(retriever="hybrid", llm="fake", sections=FAST)
    if "--ci" in sys.argv:
        sys.exit(0 if check("ci: текущая сборка", base) else 1)
    results = {
        "0 чистая сборка": check("0 чистая сборка: hybrid + ExtractiveLLM", base),
        "1 ретривер": check("1 ретривер: «упростили» до BM25 без лемматизации",
                            SuiteConfig(retriever="bm25-none", llm="fake", sections=FAST)),
        "2 промпт/модель": check("2 промпт/модель: ответы без ссылок [UN-xx п. y]",
                                 SuiteConfig(retriever="hybrid", llm="fake-nocite", sections=FAST)),
        "3 таблица норм": check("3 таблица норм: Sg для IV района 1.5 вместо 2.0", base, snow_table_bug),
    }
    print("\nитог:", ", ".join(f"{k} — {'пропущена' if ok else 'остановлена'}" for k, ok in results.items()))


if __name__ == "__main__":
    main()
