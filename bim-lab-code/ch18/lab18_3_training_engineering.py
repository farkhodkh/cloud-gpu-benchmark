# ch18/lab18_3_training_engineering.py
"""Лаба 18.3. Инженерия обучения: накопление градиентов, BatchNorm vs LayerNorm, клиппинг, warmup+cosine,
checkpoint и точное продолжение, воспроизводимость.

    python ch18/lab18_3_training_engineering.py      # ~2–4 мин на CPU (основная часть идёт на CPU намеренно)
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.dl.data import PadCollator, make_intent_loaders  # noqa: E402
from bimai.dl.models import build_model, masked_mean  # noqa: E402
from bimai.dl.train import Trainer, TrainConfig, resolve_device, seed_everything, warmup_cosine  # noqa: E402

OUT = Path("runs/ch18")


def grads_of(model) -> torch.Tensor:
    return torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])


def compare(g1, g2) -> str:
    rel = ((g1 - g2).norm() / g1.norm()).item()
    cos = torch.nn.functional.cosine_similarity(g1, g2, dim=0).item()
    return f"max|Δ| {(g1 - g2).abs().max().item():.2e}, ‖Δ‖/‖g‖ {rel:.2e}, cos {cos:.6f}"


class BagBN(nn.Module):
    """Та же bag-of-ngrams, но с BatchNorm перед выходом — чтобы увидеть, чем BN плох для накопления и NLP."""

    def __init__(self, vocab_size: int, n_classes: int = 6, d: int = 64, norm: str = "batch"):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d, padding_idx=0)
        self.norm = nn.BatchNorm1d(d) if norm == "batch" else nn.LayerNorm(d)
        self.out = nn.Linear(d, n_classes)

    def forward(self, input_ids, attention_mask):
        return self.out(torch.relu(self.norm(masked_mean(self.emb(input_ids), attention_mask))))


def part1_accumulation(vocab, loaders) -> None:
    print("== 1. Накопление градиентов: батч 64 против 4 × 16 ==")
    ds = loaders["train"].dataset
    items = [ds[i] for i in range(0, 1442, 22)][:64]                 # 64 примера всех классов
    coll = PadCollator(vocab.pad_id)
    loss_fn = nn.CrossEntropyLoss()

    def full_vs_accum(model, train_mode: bool):
        model.train(train_mode)
        model.zero_grad()
        b = coll(items)
        loss_fn(model(b["input_ids"], b["attention_mask"]), b["labels"]).backward()
        g1 = grads_of(model).clone()
        model.zero_grad()
        for k in range(4):                                            # 4 микробатча, у каждого свой паддинг
            mb = coll(items[16 * k:16 * (k + 1)])
            (loss_fn(model(mb["input_ids"], mb["attention_mask"]), mb["labels"]) / 4).backward()
        return g1, grads_of(model)

    seed_everything(18)
    tr = build_model("transformer", len(vocab), dropout=0.0)
    print(f"Transformer (LayerNorm), паддинг 64 → до {coll(items)['input_ids'].shape[1]} токенов, у микробатчей свой: "
          f"{compare(*full_vs_accum(tr, False))}")
    for norm in ("layer", "batch"):
        seed_everything(18)
        m = BagBN(len(vocab), norm=norm)
        print(f"Bag + {norm:>5}Norm (режим train): {compare(*full_vs_accum(m, True))}")
    print("→ LayerNorm нормирует каждый пример отдельно: накопление = большой батч (до ошибок округления).")
    print("→ BatchNorm считает статистики по батчу: 16 ≠ 64, градиенты другие, а на паддинге/разной длине — шум.")

    print("\nто же в обучении: Trainer, bag-модель без dropout, 3 эпохи, один и тот же порядок данных")
    res = {}
    for bs, acc in ((64, 1), (16, 4)):
        seed_everything(18)
        _, L = make_intent_loaders(batch_size=bs)
        m = build_model("bag", len(vocab), dropout=0.0)
        t = Trainer(m, TrainConfig(epochs=3, lr=5e-3, grad_accum=acc, device="cpu", verbose=False),
                    L["train"], L["val"])
        h = t.fit()
        res[(bs, acc)] = (h, torch.cat([p.detach().flatten() for p in m.parameters()]))
        print(f"  batch {bs:>2} × accum {acc}: шагов оптимизатора {t.global_step:>3}; train_loss по эпохам "
              f"{[round(r['train_loss'], 5) for r in h]}; val_loss {[round(r['val_loss'], 5) for r in h]}")
    w1, w2 = res[(64, 1)][1], res[(16, 4)][1]
    print(f"  веса после 3 эпох: max|Δ| {(w1 - w2).abs().max().item():.2e} при max|w| {w1.abs().max().item():.2f}")


def part2_clipping_and_schedule(vocab, loaders) -> None:
    print("\n== 2. warmup + cosine и клиппинг градиента ==")
    opt = torch.optim.AdamW([nn.Parameter(torch.zeros(1))], lr=1e-3)
    total = 23 * 10                                                   # 23 шага в эпохе × 10 эпох
    sch = warmup_cosine(opt, warmup_steps=23, total_steps=total, min_ratio=0.05)
    lrs = []
    for _ in range(total):
        lrs.append(sch.get_last_lr()[0])
        opt.step()
        sch.step()
    marks = [0, 11, 22, 23, 60, 115, 170, 229]
    print("шаг: " + "  ".join(f"{s:>7}" for s in marks))
    print("lr:  " + "  ".join(f"{lrs[s]:7.1e}" for s in marks))
    print("     разогрев 23 шага (1 эпоха) → пик 1e-3 → косинус → 5e-5 в конце")

    dev = resolve_device()
    for clip, warm in ((None, 0.0), (1.0, 0.0), (1.0, 0.1)):
        seed_everything(18)
        m = build_model("transformer", len(vocab), token_dropout=0.1)
        t = Trainer(m, TrainConfig(epochs=4, lr=3e-3, clip_norm=clip, warmup_ratio=warm, device=str(dev),
                                   verbose=False), loaders["train"], loaders["val"])
        h = t.fit()
        g = np.array(t.grad_norms)
        frac = (g > 1.0).mean()
        print(f"clip={str(clip):<4} warmup={warm:<3} (lr 3e-3, {dev}): норма град. до клиппинга p50 {np.median(g):.2f}, "
              f"p99 {np.percentile(g, 99):.2f}, max {g.max():.1f}; шагов с нормой > 1: {frac:.0%}; "
              f"val F1 по эпохам {[round(r['val_macro_f1'], 3) for r in h]}")


def part3_resume(vocab, loaders) -> None:
    print("\n== 3. Checkpoint и точное продолжение (CPU, Transformer с dropout) ==")
    ck = OUT / "ckpt" / "resume"
    shutil.rmtree(ck, ignore_errors=True)

    def cfg(d):
        return TrainConfig(epochs=6, lr=1e-3, device="cpu", ckpt_dir=str(ck / d), verbose=False)

    seed_everything(18)
    a = Trainer(build_model("transformer", len(vocab), token_dropout=0.1), cfg("A"), loaders["train"], loaders["val"])
    t = time.perf_counter()
    ha = a.fit()
    print(f"A: 6 эпох без остановки, {time.perf_counter() - t:.0f} с")

    seed_everything(18)
    b1 = Trainer(build_model("transformer", len(vocab), token_dropout=0.1), cfg("B"), loaders["train"], loaders["val"])
    b1.fit(max_epochs=3)                                              # «инстанс отобрали» после 3 эпох
    size = (ck / "B" / "last.pt").stat().st_size
    keys = list(torch.load(ck / "B" / "last.pt", weights_only=True).keys())
    print(f"B: 3 эпохи → last.pt {size / 2**20:.1f} МиБ, ключи: {keys}")
    del b1

    seed_everything(999)                                              # новый процесс: другое состояние RNG и весов
    b2 = Trainer(build_model("transformer", len(vocab), token_dropout=0.1), cfg("B"), loaders["train"], loaders["val"],
                 resume=ck / "B" / "last.pt")
    print(f"B: продолжение с эпохи {b2.epoch + 1}, global_step {b2.global_step}, lr {b2.scheduler.get_last_lr()[0]:.2e}")
    hb = b2.fit()

    print(f"{'эпоха':>5} {'A: train_loss':>15} {'B: после resume':>17} {'Δ':>9}")
    for ra, rb in zip(ha, hb):
        print(f"{ra['epoch']:>5} {ra['train_loss']:>15.6f} {rb['train_loss']:>17.6f} {abs(ra['train_loss'] - rb['train_loss']):>9.1e}")
    wa = torch.cat([p.detach().flatten() for p in a.raw_model.parameters()])
    wb = torch.cat([p.detach().flatten() for p in b2.raw_model.parameters()])
    print(f"веса A и B после 6 эпох: равны побитно = {torch.equal(wa, wb)}, max|Δ| = {(wa - wb).abs().max().item():.1e}")

    # отдельный прогон: продолжение без восстановления RNG — dropout и маски другие
    seed_everything(18)
    d1 = Trainer(build_model("transformer", len(vocab), token_dropout=0.1), cfg("D"), loaders["train"], loaders["val"])
    d1.fit(max_epochs=3)
    seed_everything(999)
    d2 = Trainer(build_model("transformer", len(vocab), token_dropout=0.1), cfg("D"), loaders["train"], loaders["val"])
    d2.load_checkpoint(ck / "D" / "last.pt", restore_rng=False)
    hd = d2.fit()
    print(f"без восстановления RNG: train_loss эпохи 4: {hd[3]['train_loss']:.6f} против {ha[3]['train_loss']:.6f} "
          f"(Δ {abs(hd[3]['train_loss'] - ha[3]['train_loss']):.1e}) — расхождение с первой же эпохи")


def part4_repro(vocab, loaders) -> None:
    print("\n== 4. Воспроизводимость: два запуска с одним seed ==")
    for dev in ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + \
               (["cuda"] if torch.cuda.is_available() else []):
        runs = []
        for _ in range(2):
            seed_everything(18, deterministic=(dev != "mps"))
            m = build_model("transformer", len(vocab), token_dropout=0.1)
            t = Trainer(m, TrainConfig(epochs=2, lr=1e-3, device=dev, verbose=False), loaders["train"], loaders["val"])
            h = t.fit()
            runs.append((h[-1]["train_loss"], h[-1]["val_loss"], torch.cat([p.detach().cpu().flatten()
                                                                            for p in m.parameters()])))
        (l1, v1, w1), (l2, v2, w2) = runs
        print(f"{dev:<4}: train_loss {l1:.7f} / {l2:.7f}; val_loss {v1:.7f} / {v2:.7f}; веса равны побитно: "
              f"{torch.equal(w1, w2)} (max|Δ| {(w1 - w2).abs().max().item():.1e})")
    torch.use_deterministic_algorithms(False)


if __name__ == "__main__":
    t0 = time.perf_counter()
    torch.set_num_threads(min(8, torch.get_num_threads()))
    vocab, loaders = make_intent_loaders(batch_size=32)
    part1_accumulation(vocab, loaders)
    part2_clipping_and_schedule(vocab, loaders)
    part3_resume(vocab, loaders)
    part4_repro(vocab, loaders)
    print(f"\nвремя лабы: {time.perf_counter() - t0:.0f} с")
