"""Нагрузочный тест любого OpenAI-совместимого эндпоинта (vLLM, SGLang, trtllm-serve, NIM, Ollama, mock).

Для каждого уровня конкурентности C отправляем N запросов, одновременно не больше C, со stream=True:
- TTFT (time to first token) — от отправки до первого непустого куска текста;
- TPOT (time per output token) = (E2E − TTFT) / (токенов − 1) — средний интервал между токенами;
- E2E — полное время запроса;
- пропускная способность: выходных токенов в секунду на весь сервер и запросов в секунду.
Отчёт — p50 и p95 по запросам. Число токенов берём из usage (stream_options.include_usage),
если сервер его не прислал — считаем куски.

    python -m bimai.infer.bench --url http://localhost:8000/v1 --model Qwen/Qwen3-8B-FP8 \
        --concurrency 1,4,16,64 --requests 64 --max-tokens 256
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from dataclasses import dataclass
from typing import Any

import httpx

DEFAULT_PROMPTS = [
    "Жилой дом 9 этажей в Казани, 36×14 м, монолитный каркас, суглинок",
    "Офисное здание 5 эт., высота этажа 3,6 м, 30x18, металлокаркас, Екатеринбург, песок",
    "Школа на 3 этажа в Краснодаре, кирпичные стены, S=4200 м2, супесь",
    "Склад 1 этаж 72 на 36 м, высота 7,2 м, металлический каркас, Новосибирск, суглинки",
]
SYSTEM = "Извлеки параметры здания из запроса. Ответ — только JSON."


@dataclass
class ReqStat:
    ttft: float
    e2e: float
    out_tokens: int
    ok: bool = True

    @property
    def tpot(self) -> float:
        return (self.e2e - self.ttft) / (self.out_tokens - 1) if self.out_tokens > 1 else 0.0


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


async def one_request(client: httpx.AsyncClient, url: str, model: str, prompt: str, max_tokens: int,
                      headers: dict[str, str]) -> ReqStat:
    body = {"model": model, "max_tokens": max_tokens, "temperature": 0.0, "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}
    t0 = time.perf_counter()
    ttft, chunks, usage_tokens = None, 0, None
    try:
        async with client.stream("POST", f"{url}/chat/completions", json=body, headers=headers) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data.strip() == "[DONE]":
                    break
                obj = json.loads(data)
                if obj.get("usage"):
                    usage_tokens = obj["usage"].get("completion_tokens")
                for ch in obj.get("choices", []):
                    if ch.get("delta", {}).get("content"):
                        chunks += 1
                        if ttft is None:
                            ttft = time.perf_counter() - t0
    except (httpx.HTTPError, json.JSONDecodeError):
        return ReqStat(0.0, time.perf_counter() - t0, 0, ok=False)
    e2e = time.perf_counter() - t0
    return ReqStat(ttft or e2e, e2e, usage_tokens or chunks)


async def run_level(url: str, model: str, concurrency: int, n_requests: int, max_tokens: int,
                    prompts: list[str] | None = None, api_key: str | None = None) -> dict[str, Any]:
    prompts = prompts or DEFAULT_PROMPTS
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency + 4, max_keepalive_connections=concurrency + 4)
    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0), limits=limits) as client:
        async def task(i: int) -> ReqStat:
            async with sem:
                return await one_request(client, url, model, prompts[i % len(prompts)], max_tokens, headers)

        t0 = time.perf_counter()
        stats = await asyncio.gather(*(task(i) for i in range(n_requests)))
        wall = time.perf_counter() - t0
    ok = [s for s in stats if s.ok]
    return {
        "concurrency": concurrency, "requests": n_requests, "errors": n_requests - len(ok), "wall_s": wall,
        "req_per_s": len(ok) / wall, "out_tok_per_s": sum(s.out_tokens for s in ok) / wall,
        "ttft_p50": pct([s.ttft for s in ok], 50), "ttft_p95": pct([s.ttft for s in ok], 95),
        "tpot_p50": pct([s.tpot for s in ok], 50), "tpot_p95": pct([s.tpot for s in ok], 95),
        "e2e_p50": pct([s.e2e for s in ok], 50), "e2e_p95": pct([s.e2e for s in ok], 95),
        "mean_out_tokens": statistics.mean(s.out_tokens for s in ok) if ok else 0,
    }


def sweep(url: str, model: str, levels: list[int], n_requests: int, max_tokens: int,
          api_key: str | None = None) -> list[dict[str, Any]]:
    return [asyncio.run(run_level(url, model, c, max(n_requests, c), max_tokens, api_key=api_key)) for c in levels]


def format_table(rows: list[dict[str, Any]]) -> str:
    head = (f"{'C':>4} {'req/s':>7} {'tok/s':>8} {'TTFT p50':>9} {'TTFT p95':>9} "
            f"{'TPOT p50':>9} {'E2E p95':>8} {'err':>4}")
    lines = [head]
    for r in rows:
        lines.append(f"{r['concurrency']:>4} {r['req_per_s']:7.2f} {r['out_tok_per_s']:8.1f} "
                     f"{r['ttft_p50'] * 1000:7.0f}мс {r['ttft_p95'] * 1000:7.0f}мс "
                     f"{r['tpot_p50'] * 1000:7.1f}мс {r['e2e_p95']:7.2f}с {r['errors']:>4}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="бенчмарк OpenAI-совместимого LLM-сервера")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", default="1,4,16")
    ap.add_argument("--requests", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out", default=None, help="куда сохранить JSON с результатами")
    a = ap.parse_args()
    rows = sweep(a.url, a.model, [int(x) for x in a.concurrency.split(",")], a.requests, a.max_tokens,
                 api_key=os.environ.get("OPENAI_API_KEY"))
    print(format_table(rows))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
