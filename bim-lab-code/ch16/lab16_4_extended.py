# ch16/lab16_4_extended.py
"""Лаба 16.4. Расширенный Capstone: шесть запросов разных намерений через bimai.capstone.

  A. Калибровка порога маршрутизатора гл. 19 (ONNX rubert-tiny2) на половине ручного теста → intent_threshold.json.
  B. Прогон полностью локально: намерение ORT CPU, эмбеддинги e5 PyTorch, реранкер OrtReranker (гл. 21).
  C. Если есть образ normabim-triton:26.11 — поднимаем стек гл. 20 (Triton + шлюз), повторяем прогон с
     эмбеддингами и реранкером через Triton, сравниваем ответы и задержки, гасим стек (compose down: только
     контейнеры и сеть этого проекта; образы и тома не трогаем).

  python ch16/lab16_4_extended.py              # A + B + C (C — если есть Docker и образ)
  python ch16/lab16_4_extended.py --no-triton  # A + B
"""
import hashlib
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from bimai.capstone import (  # noqa: E402
    ORT_INTENT,
    THRESHOLD_FILE,
    CapstoneConfig,
    CapstoneSystem,
    calibrate_threshold,
)

OUT = Path("runs/ch16")
COMPOSE = ["docker", "compose", "-f", "triton-server/compose.yaml"]
IMAGE = "normabim-triton:26.11"
PROMPTS = {
    "norms": "Какая нормативная снеговая нагрузка для IV снегового района?",
    "design": "Жилой дом 9 этажей в Казани, 36×14 м, монолитный каркас, суглинок",
    "estimate": "Посчитай смету: трёхэтажный жилой дом из кирпича в Краснодаре, 24×12 м, грунт песок",
    "loads": "Проверь основание фундамента: офисное здание 5 этажей в Новосибирске, 30×18 м, монолитный каркас, суглинок",
    "docs": "Какие разделы должна содержать проектная документация?",
    "offtopic": "Посоветуй хороший рецепт борща",
}


def calibrate() -> dict:
    """Порог — на половине ручного теста (calib), проверка — на другой половине (eval). Делим по хешу id."""
    from bimai.ds import load_intents
    from bimai.hf.infer import IntentClassifierORT

    df = load_intents()
    test = df[df.split == "test"]
    half = test.id.map(lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16) % 2)
    clf = IntentClassifierORT(ORT_INTENT, threads=2)

    def conf_ok(part):
        p = clf.predict(part.text.tolist())
        return [x.confidence for x in p], [x.intent == y for x, y in zip(p, part.intent)]

    c_conf, c_ok = conf_ok(test[half == 0])
    best = calibrate_threshold(c_conf, c_ok, target_acc=0.95)
    e_conf, e_ok = conf_ok(test[half == 1])
    cov = [ok for c, ok in zip(e_conf, e_ok) if c >= best["threshold"]]
    rep = {**best, "calib_n": len(c_ok), "eval_n": len(e_ok), "eval_coverage": round(len(cov) / len(e_ok), 4),
           "eval_acc_covered": round(sum(cov) / max(1, len(cov)), 4), "eval_acc_all": round(sum(e_ok) / len(e_ok), 4),
           "model": str(ORT_INTENT.relative_to(Path.cwd())) if ORT_INTENT.is_relative_to(Path.cwd()) else str(ORT_INTENT)}
    THRESHOLD_FILE.parent.mkdir(parents=True, exist_ok=True)
    THRESHOLD_FILE.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    return rep


def run_all(system: CapstoneSystem, tag: str) -> dict:
    rows = {}
    for name, text in PROMPTS.items():
        r = system.run(text, out_dir=OUT / f"ext_{tag}" / name)
        st = {t["stage"]: t for t in r.trace}
        it, rr = st["intent"], st.get("rerank", {})
        print(f"\n[{name}] {text}")
        print(f"  {r.status:11s} намерение {r.intent} ({it.get('confidence', 0):.2f}) → {r.handler}"
              + (f"  [решено: {it['resolved']}]" if "resolved" in it else ""))
        print(f"  рантаймы: intent={it['runtime']} | rerank={rr.get('runtime', '—')} ({rr.get('calls', 0)} выз., "
              f"{rr.get('ms', 0):.0f} мс) | embed={rr.get('embed_runtime', '—')} | handler={st['handler']['runtime']}")
        print(f"  время: intent {it['ms']:.1f} мс, handler {st['handler']['ms']:.0f} мс, всего {st['total']['ms']:.0f} мс")
        print(f"  ответ: {r.answer[:160]}")
        if r.citations:
            print(f"  ссылки: {', '.join(r.citations[:5])}")
        rows[name] = {"status": r.status, "intent": r.intent, "handler": r.handler, "answer": r.answer,
                      "citations": r.citations, "key_facts": r.run.key_facts if r.run else {}, "trace": r.trace}
    return rows


def triton_up(timeout_s: int = 300) -> tuple[bool, str]:
    import httpx

    from bimai.trt.triton_repo import prepare_repository

    if subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True).returncode != 0:
        return False, f"образа {IMAGE} нет — соберите его лабой 20.1"
    prepare_repository()                                   # артефакты гл. 11/21 уже есть → только копирование
    t0 = time.perf_counter()
    p = subprocess.run(COMPOSE + ["up", "-d", "triton", "gateway"], capture_output=True, text=True)
    if p.returncode != 0:
        return False, f"compose up: {p.stderr.strip()[-300:]}"
    while time.perf_counter() - t0 < timeout_s:
        try:
            if httpx.get("http://localhost:8090/readyz", timeout=2).status_code == 200:
                return True, f"шлюз ready за {time.perf_counter() - t0:.0f} с"
        except httpx.HTTPError:
            pass
        time.sleep(2)
    return False, f"шлюз не стал ready за {timeout_s} с"


def triton_down() -> str:
    p = subprocess.run(COMPOSE + ["down"], capture_output=True, text=True)
    return (p.stderr or p.stdout).strip().replace("\n", "; ")[-400:]


def compare(local: dict, tri: dict) -> list[dict]:
    print("\n=== Сравнение: локально (ORT/PyTorch) vs Triton (ORT CPU в контейнере)")
    print(f"{'запрос':9s} {'ответ тот же':>12s} {'ключ. числа':>11s} {'rerank лок., мс':>15s} {'rerank Triton, мс':>17s} "
          f"{'всего лок.':>10s} {'всего Triton':>12s}")
    out = []
    for name in PROMPTS:
        a, b = local[name], tri[name]
        ta = {t["stage"]: t for t in a["trace"]}
        tb = {t["stage"]: t for t in b["trace"]}
        same = a["answer"] == b["answer"]
        kf = a["key_facts"] == b["key_facts"]
        ra, rb = ta.get("rerank", {}).get("ms", 0), tb.get("rerank", {}).get("ms", 0)
        print(f"{name:9s} {str(same):>12s} {str(kf):>11s} {ra:>15.0f} {rb:>17.0f} {ta['total']['ms']:>10.0f} "
              f"{tb['total']['ms']:>12.0f}")
        out.append({"prompt": name, "same_answer": same, "same_key_facts": kf, "rerank_ms_local": ra,
                    "rerank_ms_triton": rb, "rerank_calls": tb.get("rerank", {}).get("calls", 0),
                    "total_ms_local": ta["total"]["ms"], "total_ms_triton": tb["total"]["ms"]})
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict = {}
    print("=== A. Калибровка порога маршрутизатора (ONNX rubert-tiny2, гл. 19)")
    cal = calibrate()
    print(f"порог {cal['threshold']} (calib n={cal['calib_n']}: покрытие {cal['coverage']}, точность на покрытой "
          f"части {cal['acc_covered']}); eval n={cal['eval_n']}: покрытие {cal['eval_coverage']}, точность "
          f"{cal['eval_acc_covered']} (без порога {cal['eval_acc_all']})")
    report["calibration"] = cal

    print("\n=== B. Локально: ORT CPU + PyTorch e5 + OrtReranker, LLM_BACKEND=fake")
    t0 = time.perf_counter()
    local_sys = CapstoneSystem(CapstoneConfig(rerank_backend="local", embed_backend="local", llm_backend="fake"))
    print(f"сборка системы {time.perf_counter() - t0:.1f} с:")
    for s in local_sys.setup:
        print(f"  {'OK ' if s['ok'] else 'нет'} {s['part']:9s} {s['detail']}")
    report["local"] = run_all(local_sys, "local")
    report["local_setup"] = local_sys.setup

    if "--no-triton" not in sys.argv:
        print("\n=== C. Через Triton (стек гл. 20: Triton + шлюз)")
        ok, why = triton_up()
        print(f"Triton: {why}")
        report["triton_status"] = why
        try:
            if ok:
                t0 = time.perf_counter()
                tri_sys = CapstoneSystem(CapstoneConfig(triton_url="http://localhost:8000",
                                                        rerank_url="http://localhost:8090", rerank_backend="triton",
                                                        embed_backend="triton", llm_backend="fake"))
                print(f"сборка системы {time.perf_counter() - t0:.1f} с (эмбеддинги корпуса через /embed); "
                      f"версии моделей Triton: {tri_sys.model_versions}")
                for s in tri_sys.setup:
                    print(f"  {'OK ' if s['ok'] else 'нет'} {s['part']:9s} {s['detail']}")
                report["triton"] = run_all(tri_sys, "triton")
                report["comparison"] = compare(report["local"], report["triton"])
                report["triton_versions"] = tri_sys.model_versions
        finally:
            if not why.startswith("образа"):         # запускали compose (даже частично) — гасим
                print(f"\ncompose down: {triton_down()}")
    (OUT / "lab16_4.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"\nотчёт: {OUT / 'lab16_4.json'}")


if __name__ == "__main__":
    main()
