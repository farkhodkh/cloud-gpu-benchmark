# ch16/normabim.py
"""NormaBIM из командной строки: текст запроса → пакет проекта (план SVG, смета, пояснительная записка, JSON).

  python ch16/normabim.py "Жилой дом 9 этажей в Казани, 36×14 м, монолитный каркас, суглинок"
  python ch16/normabim.py "Жилой дом в Казани, монолит" -i                 # диалог уточнений в терминале
  python ch16/normabim.py "Жилой дом в Казани, монолит" -a "9 этажей" -a "36 на 14 м" -a "суглинок"
  python ch16/normabim.py "..." --retriever hybrid --llm hf                # E5 + BM25, Qwen3-0.6B для спецификации
  python ch16/normabim.py "..." --llm openai --model Qwen/Qwen3.8-27B-FP8  # vLLM по OPENAI_BASE_URL
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.pipeline import merge_answers, run  # noqa: E402


def make_llm(kind: str, model: str):
    if kind == "none":
        return None
    from bimai.services.config import Settings
    from bimai.services.llm_backend import make_llm as factory

    import os
    return factory(Settings(llm_backend=kind, llm_model=model, openai_base_url=os.environ.get("OPENAI_BASE_URL", "")))


def slug(text: str) -> str:
    return re.sub(r"[^\w]+", "_", text.lower())[:40].strip("_")


def main() -> None:
    ap = argparse.ArgumentParser(description="NormaBIM: от текста запроса до пакета для BIM")
    ap.add_argument("text")
    ap.add_argument("-a", "--answer", action="append", default=[], help="ответ на уточняющий вопрос (можно несколько)")
    ap.add_argument("-i", "--interactive", action="store_true", help="задавать уточняющие вопросы в терминале")
    ap.add_argument("--retriever", default="bm25", help="bm25 | hybrid | hybrid-onnx")
    ap.add_argument("--llm", default="none", help="none | fake | hf | openai")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--out", default=None, help="папка артефактов (по умолчанию runs/ch16/cli/<запрос>)")
    args = ap.parse_args()

    from bimai.services.resources import make_retriever

    retriever = make_retriever(args.retriever)
    llm = make_llm(args.llm, args.model)
    text = merge_answers(args.text, args.answer)
    while True:
        out = Path(args.out or f"runs/ch16/cli/{slug(text)}")
        res = run(text, llm=llm, retriever=retriever, out_dir=out)
        if res.status != "needs_input":
            break
        print("Нужно уточнить:")
        for q in res.questions:
            print("  -", q)
        if not args.interactive:
            print('Добавьте ответы: -a "..." или запустите с -i')
            return
        answers = [input(f"{q}\n> ") for q in res.questions]
        text = merge_answers(text, answers)
    if res.status != "done":
        print(f"Статус: {res.status}. {' '.join(res.questions)} {res.error}")
        return
    k = res.key_facts
    print(f"Готово: {text}")
    print(f"  {k['city']}: снег {k['snow_district']} (Sg = {k['Sg_kpa']} кПа), ветер {k['wind_district']} "
          f"(w0 = {k['w0_kpa']} кПа), промерзание {k['frost_depth_m']} м, R0 = {k['R0_kpa']} кПа")
    print(f"  этажей {k['levels']}, {k['structural_system']}, фундамент {k['foundation_types']} на глубине "
          f"{k['foundation_depth_m']} м, max p/R = {k['max_utilization']}")
    print(f"  требований норм {k['requirements']} (со ссылками {k['cited_requirements']}), команд BIM {k['bim_commands']}, "
          f"смета {k['estimate_total_rub'] / 1e6:.1f} млн ₽ с НДС")
    print(f"  файлы: {res.artifacts_dir}/ ({', '.join(Path(p).name for p in res.files.values())})")


if __name__ == "__main__":
    main()
