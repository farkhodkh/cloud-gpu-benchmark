#!/usr/bin/env python3
"""TTFT/decode benchmark: Qwen3-8B, vLLM, уникальные промпты (без prefix-cache эффекта)."""
import json, time, statistics, uuid, urllib.request

URL = "http://localhost:8000/v1/chat/completions"
TOKENIZE = "http://localhost:8000/tokenize"
MODEL = "Qwen/Qwen3-8B"
RUNS = 5
MAX_TOKENS = 256

SENT = ("Трансформер — архитектура нейросетей на основе механизма внимания: "
        "каждый слой применяет многоголовое внимание и полносвязную сеть "
        "с остаточными связями и нормализацией. ")

def make_prompt(n_sentences, run_id):
    return " ".join(f"[{run_id}-{k:03d}] " + SENT for k in range(n_sentences))

def n_tokens(text):
    try:
        payload = json.dumps({"model": MODEL,
                              "messages": [{"role": "user", "content": text}]}).encode()
        req = urllib.request.Request(TOKENIZE, data=payload,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)["count"]
    except Exception:
        return len(text) // 3

def one_run(prompt):
    payload = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.6,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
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

def bench(name, n_sentences):
    ttfts, decodes, totals = [], [], 0
    lens = []
    for _ in range(RUNS):
        run_id = uuid.uuid4().hex[:8]
        prompt = make_prompt(n_sentences, run_id)
        lens.append(n_tokens(prompt))
        ttft, decode, total, n = one_run(prompt)
        ttfts.append(ttft); decodes.append(decode); totals = total
        time.sleep(0.2)
    row = {"prompt": name, "prompt_tokens": lens[0],
           "ttft_ms_median": round(statistics.median(ttfts) * 1000, 1),
           "ttft_ms_min": round(min(ttfts) * 1000, 1),
           "ttft_ms_max": round(max(ttfts) * 1000, 1),
           "decode_tok_s_median": round(statistics.median(decodes), 1),
           "runs": RUNS, "max_tokens": MAX_TOKENS, "mode": "unique_prompts"}
    print(f"{name:6s} | промпт ~{lens[0]:5d} ток | TTFT {row['ttft_ms_median']:8.1f} мс "
          f"(min {row['ttft_ms_min']:.0f} / max {row['ttft_ms_max']:.0f}) "
          f"| decode {row['decode_tok_s_median']:6.1f} ток/с")
    return row

print("Прогрев...")
one_run("Привет! Ответь одним словом: работает ли бенчмарк?")
print("Замеры (уникальный промпт на каждый прогон):\n")
results = [bench("short", 0 and 0 or 0) for _ in ()]
results = [
    bench("short", 1),
    bench("medium", 25),
    bench("long", 100),
]

with open("results_ttft_cold.json", "w", encoding="utf-8") as f:
    json.dump({"model": MODEL, "date": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
               "gpu": "RTX 4090 24GB", "results": results}, f, ensure_ascii=False, indent=2)
print("\nСохранено в results_ttft_cold.json")
