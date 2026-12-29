# ch16/lab16_5_report.py
"""Лаба 16.5. Benchmark Report Capstone: собирает уже сделанные замеры глав 17–22 и лабы 16.4 в один
runs/ch16/CAPSTONE_REPORT.md. Ничего тяжёлого не пересчитывает: читает JSON/логи; чего нет — пишет «нет данных»
и команду, которая это создаст. GPU-строки — явно «не измерено (нужен облачный GPU)».

  python ch16/lab16_5_report.py
"""
import json
import platform
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "runs"
OUT = R / "ch16" / "CAPSTONE_REPORT.md"
NA = "нет данных"
GPU = "не измерено (нужен облачный GPU)"


def jload(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def grep(p: Path, pattern: str, group: int = 1) -> str:
    if not p.exists():
        return NA
    m = re.findall(pattern, p.read_text(encoding="utf-8", errors="replace"))
    if not m:
        return NA
    last = m[-1]
    return last[group - 1] if isinstance(last, tuple) else last


def f3(x) -> str:
    return f"{x:.3f}" if isinstance(x, (int, float)) else str(x)


def quality() -> list[str]:
    ch17 = jload(R / "ch17/intent_clf.json") or {}
    ch19 = (jload(R / "ch19/intent-classifier/metrics.json") or {}).get("metrics", {})
    cal = jload(R / "ch16/intent_threshold.json") or {}
    rr = jload(R / "ch21/lab21_1_metrics.json") or {}
    log22 = R / "ch22/lab22_2.log"
    ece = grep(log22, r"clf\.ece\s+≤ [\d.]+\s+\S+\s+([\d.]+)")
    log3 = R / "ch22/lab22_3.log"
    tail = log3.read_text(encoding="utf-8").split("--with-ch15")[-1] if log3.exists() else ""
    gate15 = NA if not tail else ("ПРОЙДЕН" if "ИТОГ: ПРОЙДЕН" in tail else "НЕ ПРОЙДЕН")
    onnx = rr.get("ONNX dynamo, ORT CPU", {})
    return [
        "## 1. Качество моделей", "",
        "| Компонент | Метрика | Значение | Источник |", "|---|---|---:|---|",
        f"| намерения, TF-IDF + LogReg (гл. 17) | test macro-F1 | {f3(ch17.get('test_macro_f1', NA))} | runs/ch17/intent_clf.json |",
        f"| намерения, rubert-tiny2 (гл. 19) | test macro-F1 / accuracy | {f3(ch19.get('test_macro_f1', NA))} / "
        f"{f3(ch19.get('test_accuracy', NA))} | runs/ch19/intent-classifier/metrics.json |",
        f"| намерения, калибровка (ECE, гл. 22) | ECE | {ece} | runs/ch22/lab22_2.log |",
        f"| порог маршрутизатора (лаба 16.4) | порог / покрытие / точность на eval | {cal.get('threshold', NA)} / "
        f"{cal.get('eval_coverage', NA)} / {cal.get('eval_acc_covered', NA)} | runs/ch16/intent_threshold.json |",
        f"| гибридный поиск без реранкера (гл. 06/21) | MRR / recall@5 | {f3(rr.get('гибрид без реранкера', {}).get('mrr', NA))} / "
        f"{f3(rr.get('гибрид без реранкера', {}).get('recall@5', NA))} | runs/ch21/lab21_1_metrics.json |",
        f"| + реранкер ONNX, ORT CPU (гл. 21) | MRR / top-1 согласие с PyTorch | {f3(onnx.get('mrr', NA))} / "
        f"{f3(onnx.get('top1_agree', NA))} | runs/ch21/lab21_1_metrics.json |",
        f"| системный барьер гл. 15 из MLOps (`mlops.gate --with-ch15`) | итог | {gate15} | runs/ch22/lab22_3.log |", ""]


def capstone_e2e() -> list[str]:
    d = jload(R / "ch16/lab16_4.json")
    if not d:
        return ["## 2. Сквозной прогон Capstone", "", f"{NA}: запустите `python ch16/lab16_4_extended.py`.", ""]
    out = ["## 2. Сквозной прогон Capstone (лаба 16.4, Mac, CPU)", "",
           "| Запрос | Статус | Намерение → обработчик | Рантайм намерения | Реранкер: вызовов, мс (локально) | "
           "Всего, мс (локально) | Реранкер, мс (Triton) | Всего, мс (Triton) | Ответ тот же |",
           "|---|---|---|---|---:|---:|---:|---:|---|"]
    cmp = {c["prompt"]: c for c in d.get("comparison", [])}
    for name, row in d["local"].items():
        st = {t["stage"]: t for t in row["trace"]}
        rr = st.get("rerank", {})
        c = cmp.get(name)
        tri = f"{c['rerank_ms_triton']:.0f} | {c['total_ms_triton']:.0f} | {c['same_answer']}" if c else "— | — | —"
        out.append(f"| {name} | {row['status']} | {row['intent']} → {row['handler']} | {st['intent']['runtime']} | "
                   f"{rr.get('calls', 0)}, {rr.get('ms', 0):.0f} | {st['total']['ms']:.0f} | {tri} |")
    out += ["", f"Triton: {d.get('triton_status', 'не запускался (--no-triton)')}; версии моделей: "
                f"{d.get('triton_versions', {}) or '—'}.", ""]
    return out


def performance() -> list[str]:
    bench = (R / "ch21/BENCHMARK.md")
    rows = []
    if bench.exists():
        section = ""
        for ln in bench.read_text(encoding="utf-8").splitlines():
            if ln.startswith("## "):
                section = ln[3:].strip()            # «reranker: batch 20 × seq 128», «e5-small: batch 32 × seq 128»
            if section.startswith(("reranker: batch", "e5-small: batch")) and \
                    re.match(r"\| (ort-coreml-static|pytorch-eager-sdpa|ort-cpu) \| (fp32|int8-dyn-mm) \|", ln):
                cells = [c.strip() for c in ln.strip("|").split("|")]
                what, unit = section.split(": batch ")[0], "пар/с" if section.startswith("reranker") else "текстов/с"
                shape = section.split("batch ")[1].replace(" × seq ", "×")
                rows.append(f"| {what} {cells[0]} {cells[1]}, {shape} (гл. 21) | {cells[3]} | {cells[4]} | "
                            f"{cells[5]} {unit} | Mac M4 Pro | runs/ch21/BENCHMARK.md |")
    b = jload(R / "ch20/batching.json") or {}
    for r in b.get("S1", []):
        if r["concurrency"] == 32:
            rows.append(f"| Triton e5, {r['config']}, конкурентность 32 (гл. 20) | {r['p50_ms']:.0f} | "
                        f"{r['p95_ms']:.0f} | {r['rps']:.0f} запр/с (ср. батч {r['avg_batch']:.0f}) | Mac, Docker CPU | "
                        f"runs/ch20/batching.json |")
    m = re.search(r"p50 (\d+) мс, p95 (\d+) мс, ([\d.]+) запр/с", (R / "ch20/lab20_4.log").read_text(encoding="utf-8")) \
        if (R / "ch20/lab20_4.log").exists() else None
    if m:
        rows.append(f"| шлюз /rerank + /embed, конкурентность 4 (гл. 20) | {m[1]} | {m[2]} | {m[3]} запр/с | "
                    f"Mac, Docker CPU | runs/ch20/lab20_4.log |")
    rps = grep(R / "ch22/lab22_5.log", r"запросов за [\d.]+ с \((\d+) RPS")
    rows.append(f"| сервис намерений через Triton (гл. 22), последовательно | — | — | {rps} RPS | Mac, Docker CPU | "
                f"runs/ch22/lab22_5.log |")
    gpu = [("реранкер TensorRT FP16 (`rerank_trt`, гл. 20–21)", "RTX 4090/5090 или L40S", "ch20/lab20_5_gpu_bench.py"),
           ("e5 TensorRT / ORT TensorRT EP (гл. 21)", "RTX 4090/5090", "ch21/lab21_3_trt_build.py"),
           ("сервис намерений, Triton KIND_GPU (гл. 22)", "RTX 4090", "лаба 22.7"),
           ("LLM Qwen3-8B на vLLM: токенов/с, TTFT (гл. 11/14)", "RTX 5090 32 GB / L40S", "лаба 14.2-gpu"),
           ("весь Capstone на одной GPU (лаба 16.5, раздел «Облако»)", "RTX 5090 / L40S", "helm values-gpu.yaml")]
    return (["## 3. Производительность", "", "| Что | p50, мс | p95, мс | Пропускная способность | Железо | Источник |",
             "|---|---:|---:|---|---|---|"] + rows +
            [f"| {name} | {GPU} | — | — | {hw} | {how} |" for name, hw, how in gpu] + [""])


def cost() -> list[str]:
    out = ["## 4. Стоимость облачного прогона (оценка, не аренда)", "",
           "Капстоун на одной GPU-VM, 3 часа (развёртывание, прогон демо, Benchmark). `python cloud/cost_calc.py`:", "",
           "```text"]
    for gpu in ("RTX5090", "L40S"):
        p = subprocess.run([sys.executable, str(ROOT / "cloud/cost_calc.py"), "--gpu", gpu, "--hours", "3"],
                           capture_output=True, text=True, cwd=ROOT)
        out += [f"$ python cloud/cost_calc.py --gpu {gpu} --hours 3"] + (p.stdout.strip().splitlines() or [NA])
    prices = ROOT / "cloud/prices.yaml"
    dt = grep(prices, r'date: "([\d-]+)"')
    out += ["```", "", f"Цены — снимок `cloud/prices.yaml` от {dt}; перед арендой сверить на сайте провайдера.", ""]
    return out


def main() -> None:
    lines = ["# NormaBIM Capstone — Benchmark Report", "",
             f"Сформирован {date.today().isoformat()} скриптом `ch16/lab16_5_report.py` из артефактов глав 17–22 и "
             f"лабы 16.4. Машина сборки отчёта: {platform.system()} {platform.machine()}, Python {platform.python_version()}.",
             "Все числа — из файлов в `runs/`; строки GPU помечены «не измерено» до прогона в облаке.", ""]
    lines += quality() + capstone_e2e() + performance() + cost()
    lines += ["## 5. Выводы для работодателя", "",
              "- маршрутизатор намерений снимает с LLM и агентов запросы вне темы и вопросы по нормам за ~1 мс;",
              "- реранкер — самая дорогая часть CPU-конвейера: на GPU он переезжает в TensorRT (Triton `rerank_trt`);",
              "- LLM обслуживается vLLM (OpenAI API), не Triton: генерации нужен PagedAttention и непрерывный батчинг;",
              "- качество каждой новой модели проверяет барьер (гл. 15 + гл. 22) до выкатки; откат — сменой алиаса.", ""]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n→ {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.1f} КБ)")


if __name__ == "__main__":
    main()
