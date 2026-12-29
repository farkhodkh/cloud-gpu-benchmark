"""Benchmark Report (гл. 21, лаба 21.4): JSON-результаты любых бэкендов → markdown-отчёт.

    python -m bimai.trt.report runs/ch21/results --out runs/ch21/BENCHMARK.md
    python -m bimai.trt.report runs/ch21/results cloud_results/ --batch 20 --seq 128

Отчёт отвечает на три вопроса работодателя/заказчика:
1. Насколько быстрее? — p50/p95 и пропускная способность в одной рабочей точке (batch × seq) + ускорение
   относительно базовой линии (PyTorch eager FP32 той же модели).
2. Чего это стоило? — ΔMRR и согласие ранжирования с FP32 (top-1, Kendall τ), память.
3. Что ещё не измерено? — ожидаемые GPU-строки, которых нет, перечислены явно (а не молча пропущены).
"""
from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from .bench import load_rows

EXPECTED_GPU = [  # (backend, precision, откуда берётся)
    ("ort-cuda", "fp32", "ch21/lab21_3_trt_build.py --ort"),
    ("ort-trt", "fp16", "ch21/lab21_3_trt_build.py --ort"),
    ("trt", "fp32", "ch21/lab21_3_trt_build.py"),
    ("trt", "fp16", "ch21/lab21_3_trt_build.py"),
    ("trt", "int8-qdq", "ch21/lab21_3_trt_build.py"),
    ("trt", "fp8", "ch21/lab21_3_trt_build.py (только SM ≥ 8.9)"),
    ("triton-rerank_trt", "fp16", "ch20/lab20_5_gpu_bench.py"),
]
BASELINES = ("pytorch-eager", "pytorch-eager-sdpa", "ort-cpu")


def _f(x: Any, fmt: str = ".1f", dash: str = "—") -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return dash
    return format(x, fmt)


def _mem(r: dict) -> str:
    return "—" if r.get("mem_source", "rss") == "rss" else _f(r.get("mem_mb"), ".0f")


def baseline_for(rows: list[dict], model: str, batch: int, seq: int) -> dict | None:
    for b in BASELINES:
        for r in rows:
            if (r["model"], r["backend"], r["precision"], r["batch"], r["seq_len"]) == (model, b, "fp32", batch, seq):
                return r
    return None


def ref_accuracy(rows: list[dict], model: str) -> dict:
    """Качество FP32 — точка отсчёта для Δ. Берём любую FP32-строку с MRR."""
    for r in rows:
        if r["model"] == model and r["precision"] == "fp32" and "mrr" in r.get("accuracy", {}):
            return r["accuracy"]
    return {}


def render(rows: list[dict], *, batch: int | None = None, seq: int | None = None, title: str = "") -> str:
    out = [f"# Benchmark Report{': ' + title if title else ''}", ""]
    hosts = sorted({r.get("host", "?") for r in rows})
    out += ["Машины: " + "; ".join(hosts), "",
            "Метрики: p50/p95 — задержка одного вызова (мс); пропускная способность — пар (или текстов) в секунду "
            "при p50; ускорение — к базовой линии той же модели и формы (PyTorch eager FP32, иначе ORT CPU FP32). "
            "ΔMRR — к FP32 на 80 вопросах retrieval_qa; top-1 и τ — согласие ранжирования с FP32. "
            "Память — только измеренная для модели (VRAM engine / nvidia-smi); пиковый RSS процесса Python "
            "накапливается за всю лабу и для сравнения не годится, поэтому не показывается.", ""]
    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)
    for model, mrows in by_model.items():
        shapes = sorted({(r["batch"], r["seq_len"]) for r in mrows})
        if batch and seq:
            shapes = [s for s in shapes if s == (batch, seq)] or shapes
        # рабочая точка — самая представленная форма (или заданная флагами)
        main = max(shapes, key=lambda s: sum((r["batch"], r["seq_len"]) == s for r in mrows))
        is_grid = lambda r: str(r.get("notes", "")).startswith("сетка")       # noqa: E731
        sel = [r for r in mrows if (r["batch"], r["seq_len"]) == main and not is_grid(r)]
        base = baseline_for(mrows, model, *main)
        acc0 = ref_accuracy(mrows, model)
        out += [f"## {model}: batch {main[0]} × seq {main[1]}", "",
                "| бэкенд | точность | устройство | p50, мс | p95, мс | элем./с | ускорение | память, МБ | MRR | ΔMRR | top-1 | τ |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in sorted(sel, key=lambda r: r["p50_ms"]):
            a = r.get("accuracy", {})
            sp = base["p50_ms"] / r["p50_ms"] if base else float("nan")
            d_mrr = a["mrr"] - acc0["mrr"] if "mrr" in a and "mrr" in acc0 else float("nan")
            out.append(f"| {r['backend']} | {r['precision']} | {r.get('device', '')} | {_f(r['p50_ms'])} | "
                       f"{_f(r['p95_ms'])} | {_f(r['throughput'], '.0f')} | {_f(sp, '.2f')}× | "
                       f"{_mem(r)} | {_f(a.get('mrr'), '.3f')} | {_f(d_mrr, '+.3f')} | "
                       f"{_f(a.get('top1_agree'), '.2f')} | {_f(a.get('kendall_tau'), '.3f')} |")
        if base:
            out += ["", f"Базовая линия: {base['backend']} {base['precision']} — {base['p50_ms']:.1f} мс."]
        # сетка batch × seq, если есть
        grid = [r for r in mrows if is_grid(r)]
        gb, gs = sorted({r["batch"] for r in grid}), sorted({r["seq_len"] for r in grid})
        if len(gb) > 1 and len(gs) > 1:
            cell = {(r["batch"], r["seq_len"]): r for r in grid}
            g0 = grid[0]
            out += ["", f"### {model}: {g0['backend']} {g0['precision']}, сетка batch × seq (p50 мс / элем. в с)", "",
                    "| batch | " + " | ".join(f"seq {s}" for s in gs) + " |", "|---|" + "---:|" * len(gs)]
            for b in gb:
                out.append(f"| {b} | " + " | ".join(
                    f"{cell[(b, s)]['p50_ms']:.1f} / {cell[(b, s)]['throughput']:.0f}" if (b, s) in cell else "—"
                    for s in gs) + " |")
        other = [r for r in mrows if (r["batch"], r["seq_len"]) != main and not is_grid(r)]
        if other:
            out += ["", f"### {model}: другие замеры (другие формы, реальные запросы, сервер)", "",
                    "| бэкенд | точность | batch × seq | p50, мс | p95, мс | элем./с | примечание |",
                    "|---|---|---|---:|---:|---:|---|"]
            for r in sorted(other, key=lambda r: (r["backend"], r["p50_ms"])):
                shape = f"{r['batch']} × {r['seq_len'] or 'longest'}"
                out.append(f"| {r['backend']} | {r['precision']} | {shape} | {_f(r['p50_ms'])} | {_f(r['p95_ms'])} | "
                           f"{_f(r['throughput'], '.0f')} | {r.get('notes', '')} |")
        out.append("")
    have = {(r["backend"], r["precision"]) for r in rows if r["model"] == "reranker"}
    missing = [(b, p, how) for b, p, how in EXPECTED_GPU if (b, p) not in have]
    if missing:
        out += ["## Ещё не измерено (нужен GPU NVIDIA)", "", "| бэкенд | точность | как получить строку |",
                "|---|---|---|"] + [f"| {b} | {p} | `{how}` |" for b, p, how in missing] + [""]
    fastest = min((r for r in rows if r["model"] == "reranker" and r["seq_len"] >= 128
                   and not str(r.get("notes", "")).startswith("сетка")),
                  key=lambda r: r["p50_ms"] / max(r["batch"], 1), default=None)
    if fastest:
        out += ["## Итог", "",
                f"Самая быстрая измеренная конфигурация реранкера (на элемент): {fastest['backend']} "
                f"{fastest['precision']} ({fastest['batch']}×{fastest['seq_len']}, {fastest['p50_ms']:.1f} мс, "
                f"{fastest['host']}).", ""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Benchmark Report из JSON-результатов (гл. 21)")
    ap.add_argument("paths", nargs="+", help="файлы *.json или папки с ними")
    ap.add_argument("--out", default="runs/ch21/BENCHMARK.md")
    ap.add_argument("--batch", type=int)
    ap.add_argument("--seq", type=int)
    ap.add_argument("--title", default="NormaBIM, энкодеры RAG")
    a = ap.parse_args(argv)
    md = render(load_rows(a.paths), batch=a.batch, seq=a.seq, title=a.title)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(md, "utf-8")
    print(md)
    print(f"\n→ {a.out}")


if __name__ == "__main__":
    main()
