#!/usr/bin/env python3
"""Замер TTFT и decode rate: Qwen3-8B на vLLM, streaming, медиана по прогонам."""
import json, time, statistics, urllib.request

URL = "http://localhost:8000/v1/chat/completions"
TOKENIZE = "http://localhost:8000/tokenize"
MODEL = "Qwen/Qwen3-8B"
RUNS = 5
MAX_TOKENS = 256

FILLER = ("Трансформер — архитектура нейросетей, основанная на механизме внимания. "
          "Каждый слой применяет многоголовое внимание и полносвязную сеть "
          "с остаточными связями и нормализацией. ")

PROMPTS = [
    ("short",  "Объясни, что такое TTFT, одним предложением."),
    ("medium", FILLER * 25),
    ("long",   FILLER * 100),
]

def n_tokens(text):
    """Точное число токенов промпта через /tokenize, с запасным вариантом."""
    try:
        payload = json.dumps({"model": MODEL,
                              "messages": [{"role": "user", "content": text}]}).encode()
        req = urllib.request.Request(TOKENIZE, data=payload,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)["count"]
    except Exception:
        return len(text) // 3  # грубая оценка

def one_run(prompt):
    payload = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.6,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(URL, data=payload,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft, chunks, usage = None, 0, None
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("choices") and obj["choices"][0].get("delta", {}).get("content"):
                chunks += 1
                if ttft is None:
                    ttft = time.perf_counter() - t0
    total = time.perf_counter() - t0
    n = usage["completion_tokens"] if usage else chunks
    decode = (n - 1) / (total - ttft) if ttft and n > 1 else 0.0
    return ttft, decode, total, n

def bench(name, prompt):
    ttfts, decodes, totals, lens = [], [], [], n_tokens(prompt)
    for _ in range(RUNS):
        ttft, decode, total, n = one_run(prompt)
        ttfts.append(ttft); decodes.append(decode); totals.append(total)
    row = {"prompt": name, "prompt_tokens": lens,
           "ttft_ms_median": round(statistics.median(ttfts) * 1000, 1),
           "ttft_ms_min": round(min(ttfts) * 1000, 1),
           "decode_tok_s_median": round(statistics.median(decodes), 1),
           "total_s_median": round(statistics.median(totals), 2),
           "runs": RUNS, "max_tokens": MAX_TOKENS}
    print(f"{name:6s} | промпт {lens:5d} ток | TTFT {row['ttft_ms_median']:8.1f} мс "
          f"| decode {row['decode_tok_s_median']:6.1f} ток/с "
          f"| полный ответ {row['total_s_median']:5.2f} с")
    return row

print("Прогрев (не учитывается в статистике)...")
one_run(PROMPTS[0][1])
print("Прогрев выполнен. Запуски:\n")
results = [bench(name, p) for name, p in PROMPTS]

with open("results_ttft.json", "w", encoding="utf-8") as f:
    json.dump({"model": MODEL, "date": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
               "gpu": "RTX 4090 24GB", "results": results}, f, ensure_ascii=False, indent=2)
print("\nСохранено в results_ttft.json")
