# ch07/lab07_1_same_client.py
"""Лаба 07.1. Один и тот же код вызова — локальная модель в процессе и OpenAI-совместимый сервер.

Скрипт поднимает ch07/openai_server.py (Qwen3-0.6B за /v1/chat/completions), затем вызывает одну функцию
ask(llm) с HFLocalClient и с OpenAICompatClient. Потом — потоковая выдача (TTFT) и попытка вызвать Claude
без ключа (понятная ошибка вместо трейсбека).
"""
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx  # noqa: E402

from bimai.interfaces import LLMClient  # noqa: E402
from bimai.llm import AnthropicClient, CostTracker, HFLocalClient, LLMConfigError, OpenAICompatClient  # noqa: E402

PORT = 8007
BASE = f"http://127.0.0.1:{PORT}/v1"
QUESTIONS = ["Что такое коэффициент надёжности по нагрузке? Одно предложение.",
             "Назови три раздела проектной документации жилого дома. Коротко.",
             "Чем BM25 отличается от плотного поиска? Одно предложение."]


def ask(llm: LLMClient, question: str):
    """Код приложения: знает только протокол LLMClient."""
    return llm.chat([{"role": "system", "content": "Ты помощник инженера-проектировщика. Отвечай по-русски кратко."},
                     {"role": "user", "content": question}], temperature=0.0, max_tokens=80)


server = subprocess.Popen([sys.executable, "ch07/openai_server.py", "--port", str(PORT)],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    t0 = time.time()
    while True:
        try:
            if httpx.get(f"{BASE}/models", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(1)
        if time.time() - t0 > 180:
            raise SystemExit("сервер не поднялся за 180 с")
    print(f"сервер готов за {time.time() - t0:.0f} с: {httpx.get(f'{BASE}/models').json()['data'][0]['id']}")

    clients = {"HFLocalClient (в процессе)": HFLocalClient(),
               "OpenAICompatClient → :8007": OpenAICompatClient("Qwen/Qwen3-0.6B", base_url=BASE)}
    tracker = CostTracker()
    answers: dict[str, list[str]] = {}
    for name, llm in clients.items():
        ask(llm, "прогрев")
        answers[name] = []
        print(f"\n== {name}")
        for q in QUESTIONS:
            r = ask(llm, q)
            tracker.add(r, name)
            answers[name].append(r.text)
            print(f"  [{r.input_tokens}→{r.output_tokens} ток., {r.latency_s:.2f} с] {r.text[:110]!r}")
    a, b = answers.values()
    print(f"\nответы совпадают дословно: {sum(x == y for x, y in zip(a, b))}/{len(QUESTIONS)} "
          "(жадное декодирование, одна модель, один шаблон чата)")
    for model, s in tracker.summary().items():
        print(f"учёт: {model}: вызовов {s['calls']}, токенов {s['in']}→{s['out']}, ${s['usd']:.4f}")

    print("\n== Потоковая выдача через сервер (SSE)")
    remote = clients["OpenAICompatClient → :8007"]
    t0 = time.perf_counter()
    first, pieces = None, []
    for piece in remote.stream([{"role": "user", "content": "Перечисли разделы проектной документации."}],
                               max_tokens=100):
        first = first or time.perf_counter() - t0
        pieces.append(piece)
    total = time.perf_counter() - t0
    print(f"первый фрагмент через {first:.2f} с, весь ответ за {total:.2f} с, фрагментов {len(pieces)}")
    print(f"  {''.join(pieces)[:120]!r}")
finally:
    server.terminate()
    server.wait(10)

print("\n== Claude API без ключа")
try:
    AnthropicClient("claude-opus-5-5")
except LLMConfigError as e:
    print(f"LLMConfigError: {e}")
