# ch16/lab16_1_end_to_end.py
"""Лаба 16.1. Сквозной прогон NormaBIM на трёх разных запросах + диалог уточнений.

Поиск — гибрид E5 + BM25 (гл. 06); LLM по умолчанию не нужна (детерминированный путь), с --llm hf первый
запрос дополнительно прогоняется с Qwen3-0.6B (build_spec mode="auto") — видно, какие темы приняла проверка.

  python ch16/lab16_1_end_to_end.py
  python ch16/lab16_1_end_to_end.py --llm hf
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.pipeline import merge_answers, run  # noqa: E402
from bimai.services.resources import make_retriever  # noqa: E402

OUT = Path("runs/ch16")
PROMPTS = {
    "kazan": "Жилой дом 9 этажей в Казани, 36×14 м, монолитный каркас, суглинок",
    "krasnodar": "Трёхэтажный жилой дом из кирпича в Краснодаре, 24×12 м, грунт песок",
    "novosibirsk": "Офисное здание 5 этажей в Новосибирске, 30×18 м, монолитный каркас, суглинок",
}


def show(name: str, res) -> dict:
    k = res.key_facts
    steps = " | ".join(f"{s['step']} {s['seconds'] * 1000:.0f} мс" for s in res.trace)
    print(f"\n=== {name}: {res.text}")
    print(f"статус {res.status}; {steps}")
    print(f"  климат: снег {k['snow_district']} (Sg = {k['Sg_kpa']} кПа), ветер {k['wind_district']} (w0 = {k['w0_kpa']} кПа), "
          f"промерзание {k['frost_depth_m']} м; грунт {k['soil']}, R0 = {k['R0_kpa']} кПа; R0тр = {k['R0tr']}")
    print(f"  решения: этажей {k['levels']}, {k['structural_system']}, фундамент {k['foundation_types']} "
          f"d = {k['foundation_depth_m']} м, max p/R = {k['max_utilization']} (все OK: {k['all_checks_ok']})")
    print(f"  требований {k['requirements']} (со ссылками {k['cited_requirements']}), команд BIM {k['bim_commands']}, "
          f"смета {k['estimate_total_rub'] / 1e6:.2f} млн ₽")
    sizes = ", ".join(f"{Path(p).name} {Path(p).stat().st_size / 1024:.0f} КБ" for p in res.files.values())
    print(f"  файлы {res.artifacts_dir}: {sizes}")
    return {"name": name, "text": res.text, "key_facts": k, "trace": res.trace}


def main() -> None:
    t0 = time.perf_counter()
    retriever = make_retriever("hybrid")
    print(f"индекс: гибрид E5-small + BM25, {time.perf_counter() - t0:.1f} с")
    rows = []
    for name, text in PROMPTS.items():
        rows.append(show(name, run(text, llm=None, retriever=retriever, out_dir=OUT / name)))

    print("\n=== Диалог уточнений")
    text = "Нужен жилой дом в Казани, монолитный каркас"
    r1 = run(text, llm=None, retriever=retriever)
    print(f"Пользователь: {text}\nNormaBIM ({r1.status}, не хватает {r1.request.missing}):")
    for q in r1.questions:
        print("  ?", q)
    answers = ["12 этажей", "размеры 42 на 15 м", "грунт глина"]
    print("Пользователь:", "; ".join(answers))
    full = merge_answers(text, answers)
    rows.append(show("dialogue", run(full, llm=None, retriever=retriever, out_dir=OUT / "dialogue")))

    if "--llm" in sys.argv and sys.argv[sys.argv.index("--llm") + 1] == "hf":
        from bimai.llm import HFLocalClient
        llm = HFLocalClient("Qwen/Qwen3-0.6B")
        res = run(PROMPTS["kazan"], llm=llm, retriever=retriever, out_dir=OUT / "kazan_llm")
        print(f"\n=== Казань с Qwen3-0.6B (build_spec auto): {res.status}, "
              f"{res.trace[1]['detail']}, {res.trace[1]['seconds']:.0f} с")
        trace = json.loads((OUT / "kazan_llm" / "spec_trace.json").read_text(encoding="utf-8"))
        for t in trace:
            why = f" — {t['rejected'][0][:70]}" if t["rejected"] else ""
            print(f"  {t['topic']:20s} LLM дала {t['llm']}, принято {t['accepted']} → {t['source']}{why}")
        u = res.llm_usage["by_stage"]["spec"]
        print(f"  LLM: вызовов {u['calls']}, токенов {u['in']} вх. / {u['out']} вых.; "
              f"ключевые числа те же: {res.key_facts['Sg_kpa'] == rows[0]['key_facts']['Sg_kpa']}, "
              f"p/R {res.key_facts['max_utilization']}")
    (OUT / "lab16_1.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
