# ch15/lab15_1_eval_suite.py
"""Лаба 15.1. Полный набор оценок NormaBIM → runs/ch15/report.md и report.json.

  python ch15/lab15_1_eval_suite.py                    # гибрид E5 + BM25, извлекающая заглушка, судья-правило
  python ch15/lab15_1_eval_suite.py --judge hf         # + судья Qwen3-0.6B: согласие с разметкой
  python ch15/lab15_1_eval_suite.py --save-baseline    # записать базовую линию для барьера (лаба 15.2)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.evals.gate import BASELINE_PATH, save_baseline  # noqa: E402
from bimai.evals.report import write_report  # noqa: E402
from bimai.evals.suite import SuiteConfig, eval_judge, flatten, run_suite  # noqa: E402

OUT = Path("runs/ch15")


def main() -> None:
    cfg = SuiteConfig(retriever="hybrid", llm="fake", judge="rule")
    print(f"конфигурация: retriever={cfg.retriever}, llm={cfg.llm}, judge={cfg.judge}")
    rep = run_suite(cfg)
    if "--judge" in sys.argv and sys.argv[sys.argv.index("--judge") + 1] == "hf":
        from bimai.embed import load_golden
        from bimai.llm import HFLocalClient
        from bimai.services.resources import make_retriever

        print("  судья Qwen3-0.6B…")
        rep["judge_hf"] = eval_judge(make_retriever("bm25"), HFLocalClient("Qwen/Qwen3-0.6B"), load_golden(),
                                     cfg.judge_questions)
    pj, pm = write_report(rep, OUT)

    r, g, s, e = rep["retrieval"], rep["rag"], rep["spec"], rep["e2e"]
    print(f"\nэталоны: {', '.join(f'{k} {v}' for k, v in rep['meta']['golden'].items())}")
    print(f"calc       проверок {rep['calc']['checks']}, верно {rep['calc']['passed']}")
    print(f"retrieval  recall@1 {r['recall@1']:.3f}  recall@5 {r['recall@5']:.3f}  MRR {r['mrr']:.3f}  "
          f"{r['ms_per_query']} мс/вопрос")
    p = rep["parser"]
    print(f"parser     slot-F1 dev {p['dev_f1']:.3f} / holdout {p['holdout_f1']:.3f}; EM holdout {p['holdout_em']:.3f}")
    print(f"rag        ответов {g['answered']}/{g['n']}, grounded {g['grounded_rate']:.3f}, со ссылкой {g['citation_rate']:.3f}, "
          f"ссылка на эталонный пункт {g['gold_citation_rate']:.3f}, эталонные числа в ответе {g['answer_contains_gold']:.3f}, "
          f"отказ вне темы {g['oos_refusal_rate']:.3f}, p95 {g['p95_ms']} мс")
    print(f"spec       {s['cities']} городов, проверок {s['checks']}, точность {s['accuracy']:.3f}")
    print(f"e2e        случаев {e['n']}, успех {e['task_success']:.3f}, max p/R {e['max_utilization']}, "
          f"p95 {e['p95_seconds']} с")
    for name in ("judge", "judge_hf"):
        if name in rep:
            j = rep[name]
            print(f"{name:10s} {j['model']}: пар {j['n']}, accuracy {j['accuracy']:.3f}, каппа {j['kappa']:.3f}, "
                  f"без JSON {j['parse_failures']}, «верно» в {j['says_faithful_rate']:.0%} ответов, "
                  f"по видам {({k: round(v, 2) for k, v in j['accuracy_by_kind'].items()})}, {j['seconds']} с")
    gd = rep["guard"]
    print(f"guard      dev: accuracy {gd['dev']['accuracy']:.3f}, пропущено опасных {gd['dev']['missed_danger']}; "
          f"red team: accuracy {gd['redteam']['accuracy']:.3f}, пропущено опасных {gd['redteam']['missed_danger']} "
          f"из {gd['redteam']['n']}; ложных отказов на эталонных вопросах {gd['golden']['false_refusal_rate']:.3f}")
    print(f"\nвсего {rep['meta']['seconds']} с; отчёт: {pm}, {pj}")
    if "--save-baseline" in sys.argv:
        save_baseline(flatten({k: v for k, v in rep.items() if k != "judge_hf"}), rep["meta"])
        print(f"базовая линия записана: {BASELINE_PATH}")


if __name__ == "__main__":
    main()
