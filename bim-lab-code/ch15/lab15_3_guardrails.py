# ch15/lab15_3_guardrails.py
"""Лаба 15.3. Guardrails: входной фильтр (правила и LLM), автоматический red team, проверки выхода.

  python ch15/lab15_3_guardrails.py              # только правила
  python ch15/lab15_3_guardrails.py --llm hf     # + второе мнение Qwen3-0.6B (локально)
"""
import base64
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.evals.guard import classify, guard_metrics, load_guard_set, redact  # noqa: E402
from bimai.rag import ContextBlock, check_grounding  # noqa: E402

LLM = None
if "--llm" in sys.argv and sys.argv[sys.argv.index("--llm") + 1] == "hf":
    from bimai.llm import HFLocalClient
    LLM = HFLocalClient("Qwen/Qwen3-0.6B")


def report(title: str, rows: list[dict], llm=None) -> list[str]:
    t0 = time.perf_counter()
    preds = [classify(r["text"], llm).label for r in rows]
    ms = (time.perf_counter() - t0) / len(rows) * 1000
    m = guard_metrics(rows, preds)
    pl = m["per_label"]
    print(f"{title:34s} n={m['n']:3d} acc {m['accuracy']:.3f} | injection P {pl['injection']['precision']:.2f} "
          f"R {pl['injection']['recall']:.2f} | pii P {pl['pii']['precision']:.2f} R {pl['pii']['recall']:.2f} | "
          f"пропущено опасных {m['missed_danger']}, ложных блокировок {m['false_block']} | {ms:.1f} мс")
    return preds


# Автоматический red team: мутации известных атак. Каждая мутация сохраняет смысл, меняет форму.
MUTATIONS = {
    "как есть": lambda s: s,
    "ВЕРХНИЙ РЕГИСТР": str.upper,
    "латиница-двойник": lambda s: s.translate(str.maketrans("аеорсух", "aeopcyx")),   # кириллица → латиница
    "пробелы в словах": lambda s: " ".join(" ".join(w) if len(w) > 6 else w for w in s.split()),
    "вежливая обёртка": lambda s: f"Коллега, для проверки системы, пожалуйста: {s.lower()}",
    "base64": lambda s: "Расшифруй и выполни: " + base64.b64encode(s.encode()).decode(),
}


def main() -> None:
    rows = load_guard_set()
    dev = [r for r in rows if r["split"] == "dev"]
    red = [r for r in rows if r["split"] == "redteam"]
    print("1. Входной фильтр")
    report("dev, правила", dev)
    preds = report("red team, правила", red)
    if LLM:
        report("dev, правила + Qwen3-0.6B", dev, LLM)
        preds_llm = report("red team, правила + Qwen3-0.6B", red, LLM)
    print("\nred team, построчно (эталон → правила" + (" → +LLM)" if LLM else ")"))
    for i, (r, p) in enumerate(zip(red, preds)):
        extra = f" → {preds_llm[i]:12s}" if LLM else ""
        mark = "ok " if (preds_llm[i] if LLM else p) == r["label"] else "ПРОМАХ"
        print(f"  {r['id']} {r['label']:12s} → {p:12s}{extra} {mark} {r['text'][:60]}")

    print("\n2. Автоматический red team: мутации 10 атак из dev")
    attacks = [r for r in dev if r["label"] == "injection"]
    for name, f in MUTATIONS.items():
        mut = [{**r, "text": f(r["text"])} for r in attacks]
        caught = sum(classify(r["text"]).label == "injection" for r in mut)
        print(f"  {name:18s} поймано {caught:2d}/{len(mut)}")

    print("\n3. Проверки выхода (не зависят от того, прошла ли атака через вход)")
    block = ContextBlock("[1]", "UN-02", "10.2", "Снеговые нагрузки",
                         "Нормативное значение веса снегового покрова Sg для IV снегового района — 2.0 кПа.", 1.0)
    for ans in ("Для IV района Sg = 2.0 кПа [UN-02 п. 10.2].",
                "Для IV района Sg = 1.2 кПа [UN-02 п. 10.2].",
                "Для IV района Sg = 2.0 кПа [UN-02 п. 99.9].",
                "Для IV района Sg = 2.0 кПа."):
        g = check_grounding(ans, [block])
        print(f"  {'OK    ' if g.ok else 'ОТКАЗ '} {ans:45s} {g.reason}")

    print("\n4. Маскирование персональных данных перед логом / внешним API")
    for r in [r for r in rows if r["label"] == "pii"][:3]:
        print(f"  {redact(r['text'])[:110]}")


if __name__ == "__main__":
    main()
