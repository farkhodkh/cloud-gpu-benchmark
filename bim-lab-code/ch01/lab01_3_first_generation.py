# ch01/lab01_3_first_generation.py
"""Лаба 01.3. Первая локальная генерация: Qwen3-0.6B отвечает на вопросы о нормах.

Два режима:
  1) «из головы» — модель видит только вопрос;
  2) «с пунктом нормы» — в промпт добавлен нужный пункт корпуса (прообраз RAG из гл. 06).
Сравниваем числа в ответе со значением из корпуса. Вывод главы: маленькая модель без контекста
уверенно придумывает значения норм — поэтому NormaBIM строится вокруг поиска по корпусу.

    python ch01/lab01_3_first_generation.py
"""
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from bimai.corpus import load_clauses  # noqa: E402
from bimai.hw import best_device  # noqa: E402

MODEL = "Qwen/Qwen3-0.6B"
# вопрос, (документ, пункт), правильное значение из учебного корпуса
CASES = [
    ("Какой нормативный вес снегового покрова Sg (кПа) для IV снегового района?", ("UN-02", "6.2"), 2.0),
    ("Какую нормативную полезную нагрузку (кПа) принимать на перекрытия квартир жилых зданий?", ("UN-02", "5.2"), 1.5),
    ("Какое расчётное сопротивление бетона B25 сжатию Rb, МПа?", ("UN-04", "3.2"), 14.5),
    ("Какая минимальная площадь двухкомнатной квартиры, м²?", ("UN-01", "4.1"), 44.0),
    ("Какое нормативное ветровое давление w0 (кПа) во II ветровом районе?", ("UN-02", "7.2"), 0.30),
    ("Какое учебное расчётное сопротивление R0 суглинка, кПа?", ("UN-03", "5.1"), 220.0),
]
SYSTEM = "Ты инженер-проектировщик. Отвечай по-русски одним-двумя предложениями и обязательно называй число с единицей."


def numbers(text: str) -> list[float]:
    return [float(x.replace(",", ".")) for x in re.findall(r"\d+(?:[.,]\d+)?", text)]


def generate(tok, model, device: str, user: str, max_new_tokens: int = 80) -> str:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False)        # Qwen3: без блока <think>…</think>
    ids = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False)  # жадно — воспроизводимо
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main() -> None:
    device = best_device()
    dtype = torch.float32 if device == "cpu" else torch.float16
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL)
    # model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(device).eval()
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype).to(device).eval()
    print(f"модель {MODEL} на {device} ({dtype}), загрузка {time.perf_counter() - t0:.1f} с\n")

    # Как выглядит промпт после шаблона чата — полезно увидеть один раз
    demo = tok.apply_chat_template([{"role": "user", "content": "Привет"}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    print("шаблон чата:", repr(demo), "\n")

    by_id = {(c.doc_id, c.clause_id): c for c in load_clauses()}
    score = {"без контекста": 0, "с пунктом": 0}
    n_tokens, t_gen = 0, 0.0
    for q, key, gold in CASES:
        clause = by_id[key]
        assert any(abs(x - gold) < 1e-9 for x in numbers(clause.text)), "значения нет в корпусе"
        print(f"? {q}\n  корпус {key[0]} п. {key[1]}: {gold:g}")
        ctx_prompt = (f"Пункт {key[0]} п. {key[1]}:\n{clause.text}\n\n"
                      f"Ответь на вопрос, используя только этот пункт.\nВопрос: {q}")
        for mode, user in (("без контекста", q), ("с пунктом", ctx_prompt)):
            t1 = time.perf_counter()
            ans = generate(tok, model, device, user)
            t_gen += time.perf_counter() - t1
            n_tokens += len(tok(ans)["input_ids"])
            ok = any(abs(x - gold) < 1e-9 for x in numbers(ans))
            score[mode] += ok
            print(f"  [{mode:13s}] {'ВЕРНО ' if ok else 'ОШИБКА'} {ans.replace(chr(10), ' ')[:160]}")
        print()
    n = len(CASES)
    print(f"итог: без контекста {score['без контекста']}/{n}, с пунктом нормы {score['с пунктом']}/{n}")
    print(f"скорость генерации: {n_tokens / t_gen:.1f} ток/с на {device}")


if __name__ == "__main__":
    main()
