# ch18/lab18_4_precision_memory.py
"""Лаба 18.4. Точность вычислений и память: FP32 против BF16/FP16, GradScaler, замер памяти и скорости.

На Mac:      python ch18/lab18_4_precision_memory.py                         # MPS + CPU, ~2–4 мин
В облаке:    python ch18/lab18_4_precision_memory.py --devices cuda --size large --epochs 5
             (тот же скрипт: на CUDA память меряется torch.cuda.max_memory_allocated)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.dl.data import make_intent_loaders  # noqa: E402
from bimai.dl.models import build_model, count_parameters  # noqa: E402
from bimai.dl.profile import memory_snapshot, reset_peak_memory, time_it  # noqa: E402
from bimai.dl.train import Trainer, TrainConfig, resolve_device, seed_everything  # noqa: E402

SIZES = {   # Transformer-энкодер: d_model, слоёв, ff, голов
    "small": dict(d_model=128, layers=2, ff=256, nhead=4),
    "medium": dict(d_model=256, layers=4, ff=1024, nhead=8),
    "large": dict(d_model=512, layers=6, ff=2048, nhead=8),
}


def part1_formats() -> None:
    print("== 1. Форматы чисел ==")
    print(f"{'dtype':<10}{'бит':>4}{'макс.':>12}{'eps (шаг у 1.0)':>17}{'мин. норм.':>12}")
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        fi = torch.finfo(dt)
        print(f"{str(dt)[6:]:<10}{fi.bits:>4}{fi.max:>12.3g}{fi.eps:>17.3g}{fi.tiny:>12.3g}")
    g = torch.tensor([1e-8, 3e-5, 70000.0])
    print(f"градиент/активация {g.tolist()} →\n  fp16: {g.half().float().tolist()}  (1e-8 → 0: underflow; 70000 → inf: "
          f"overflow)\n  bf16: {g.bfloat16().float().tolist()}  (диапазон как у fp32, но ~3 значащие цифры)")
    one = torch.tensor(1.0)
    print(f"1 + 1e-3: fp32 {(one + 1e-3).item():.6f}, fp16 {(one.half() + 1e-3).item():.6f}, "
          f"bf16 {(one.bfloat16() + 1e-3).item():.6f} → поэтому веса и оптимизатор держат в fp32 (master weights)")
    s = 65536.0
    print(f"GradScaler: loss × {s:.0f} → градиент 1e-8 становится {1e-8 * s:.2e} и не обнуляется в fp16 "
          f"({torch.tensor(1e-8 * s).half().item():.2e}); перед шагом делится обратно")


def memory_estimate(n_params: int) -> str:
    w, g, adam = 4 * n_params, 4 * n_params, 8 * n_params
    return (f"оценка: веса fp32 {w / 2**20:.1f} + градиенты {g / 2**20:.1f} + AdamW (m, v) {adam / 2**20:.1f} = "
            f"{(w + g + adam) / 2**20:.1f} МиБ (16 байт/параметр) + активации (зависят от батча и длины)")


def bench(device: str, precision: str, size: str, epochs: int, loaders, vocab) -> dict:
    dev = torch.device(device)
    seed_everything(18)
    model = build_model("transformer", len(vocab), max_len=128, token_dropout=0.1, **SIZES[size])
    if dev.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
    reset_peak_memory(dev)
    before = memory_snapshot(dev)
    tr = Trainer(model, TrainConfig(epochs=epochs, lr=1e-3, precision=precision, device=device, verbose=False),
                 loaders["train"], loaders["val"])
    peak_mps = 0.0
    for _ in range(epochs):
        tr.fit(max_epochs=1)
        if dev.type == "mps":
            peak_mps = max(peak_mps, torch.mps.driver_allocated_memory() / 2**20)
    after = memory_snapshot(dev)
    h = tr.history
    sps = sum(r["samples_per_s"] for r in h[1:]) / max(1, len(h) - 1) if len(h) > 1 else h[0]["samples_per_s"]
    te = tr.evaluate(loaders["test"])
    infer_s = time_it(lambda: tr.evaluate(loaders["test"]), dev, repeat=3)
    row = {"device": device, "precision": precision, "params": count_parameters(model), "train_sps": sps,
           "infer_sps": len(loaders["test"].dataset) / infer_s, "val_f1": h[-1]["val_macro_f1"],
           "test_f1": te["macro_f1"], "loss_scale": tr.scaler.get_scale() if tr.scaler.is_enabled() else None}
    if dev.type == "cuda":
        row["peak_mib"] = after["peak_allocated_mib"]
        row["reserved_mib"] = after["reserved_mib"]
    elif dev.type == "mps":
        row["peak_mib"] = peak_mps
        row["tensors_mib"] = after["allocated_mib"] - before["allocated_mib"]
    else:
        row["peak_mib"] = after["peak_rss_mib"]          # пиковый RSS процесса (накопительный, не по прогону)
    del tr, model
    return row


def cpu_quick(precision: str, size: str, loaders, vocab, steps: int = 5) -> dict:
    """CPU: только скорость шага обучения (5 шагов после 5 шагов прогрева) — полное обучение в bf16 на CPU без нативных bf16-ядер
    заняло бы десятки минут (см. вывод)."""
    seed_everything(18)
    model = build_model("transformer", len(vocab), max_len=128, **SIZES[size])
    tr = Trainer(model, TrainConfig(epochs=1, precision=precision, device="cpu", max_steps=steps, verbose=False),
                 loaders["train"], None)
    tr.train_one_epoch()                                   # прогрев
    tr.global_step = 0
    r = tr.train_one_epoch()
    return {"device": "cpu", "precision": precision, "train_sps": r["samples_per_s"],
            "peak_mib": memory_snapshot(torch.device("cpu"))["peak_rss_mib"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", default="auto,cpu")
    ap.add_argument("--size", default="medium", choices=list(SIZES))
    ap.add_argument("--epochs", type=int, default=3)
    a = ap.parse_args()
    t0 = time.perf_counter()
    part1_formats()

    vocab, loaders = make_intent_loaders(batch_size=32)
    seed_everything(18)
    n = count_parameters(build_model("transformer", len(vocab), max_len=128, **SIZES[a.size]))
    print(f"\n== 2. Бюджет памяти: Transformer {a.size}, {n:,} параметров ==\n{memory_estimate(n)}")

    devices = []
    for d in a.devices.split(","):
        d = str(resolve_device()) if d == "auto" else d
        if d not in devices:
            devices.append(d)
    plan = []
    for d in devices:
        if d == "cpu":
            plan += [("cpu", "fp32"), ("cpu", "bf16")]
        else:
            plan += [(d, "fp32"), (d, "bf16"), (d, "fp16")]
    print(f"\n== 3. Обучение {a.epochs} эпох(и) на каждой конфигурации: {plan} ==")
    rows = []
    for d, p in plan:
        if d == "cpu":
            r = cpu_quick(p, a.size, loaders, vocab)
            rows.append(r)
            print(f"cpu  {p:<5}: обучение {r['train_sps']:6.0f} пр/с (5 шагов, только скорость), "
                  f"пиковый RSS процесса {r['peak_mib']:.0f} МиБ", flush=True)
            continue
        r = bench(d, p, a.size, a.epochs, loaders, vocab)
        rows.append(r)
        extra = f", тензоры +{r['tensors_mib']:.0f} МиБ" if "tensors_mib" in r else \
            (f", reserved {r['reserved_mib']:.0f} МиБ" if "reserved_mib" in r else "")
        print(f"{d:<4} {p:<5}: обучение {r['train_sps']:6.0f} пр/с, инференс {r['infer_sps']:6.0f} пр/с, "
              f"память {r['peak_mib']:6.0f} МиБ{extra}, val F1 {r['val_f1']:.3f}, test F1 {r['test_f1']:.3f}"
              + (f", loss scale {r['loss_scale']:.0f}" if r["loss_scale"] else ""), flush=True)
    base = {r["device"]: r for r in rows if r["precision"] == "fp32"}
    print("\nускорение относительно fp32 на том же устройстве:")
    for r in rows:
        if r["precision"] != "fp32":
            b = base[r["device"]]
            line = f"  {r['device']:<4} {r['precision']}: обучение ×{r['train_sps'] / b['train_sps']:.2f}"
            if "infer_sps" in r:
                line += f", инференс ×{r['infer_sps'] / b['infer_sps']:.2f}, Δ test F1 {r['test_f1'] - b['test_f1']:+.3f}"
            print(line)
    out = Path("runs/ch18") / f"lab18_4_{'_'.join(devices)}_{a.size}.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    print(f"\nрезультаты: {out}; время лабы {time.perf_counter() - t0:.0f} с")


if __name__ == "__main__":
    main()
