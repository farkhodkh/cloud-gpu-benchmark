# ch18/lab18_5_profiling.py
"""Лаба 18.5. Профилирование обучения: torch.profiler, трасса для TensorBoard/Perfetto, поиск узкого места.

«Наивный» конвейер, какой часто пишут с первого раза:
    - токенизация в __getitem__ (заново на каждой эпохе);
    - статический паддинг всех батчей до max_len=128 (в среднем фраза — 53 токена);
Гипотеза «тормозит токенизация» проверяется замером, а не принимается на веру: профилировщик показывает,
куда уходит время шага; затем чиним по одному и меряем эпоху.
Отдельно: num_workers > 0 на macOS (spawn) — когда помогает, а когда только мешает.

    python ch18/lab18_5_profiling.py                 # ~3–5 мин на CPU
    tensorboard --logdir runs/ch18/prof              # или открыть *.pt.trace.json в https://ui.perfetto.dev
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import torch
from torch.profiler import record_function
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.dl.data import EpochShuffleSampler, IntentDataset, PadCollator, Vocab, load_prepared  # noqa: E402
from bimai.dl.models import build_model  # noqa: E402
from bimai.dl.profile import profile_steps, sync  # noqa: E402
from bimai.dl.train import seed_everything  # noqa: E402

PROF = Path("runs/ch18/prof")


def make_loader(vocab, texts, labels, pretokenize: bool, pad_to: int | None, num_workers: int = 0, bs: int = 32):
    ds = IntentDataset(texts, labels, vocab, 128, pretokenize=pretokenize)
    return DataLoader(ds, batch_size=bs, sampler=EpochShuffleSampler(len(ds), 18), num_workers=num_workers,
                      collate_fn=PadCollator(vocab.pad_id, pad_to), persistent_workers=num_workers > 0)


class Step:
    """Один шаг обучения с метками record_function — они видны в таблице и на трассе как отдельные блоки."""

    def __init__(self, model, loader, device):
        self.model, self.loader, self.device = model.to(device), loader, device
        self.opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        self.it = iter(loader)

    def __call__(self):
        with record_function("1_data"):
            try:
                b = next(self.it)
            except StopIteration:
                self.it = iter(self.loader)
                b = next(self.it)
            b = {k: v.to(self.device) for k, v in b.items()}
        with record_function("2_forward"):
            loss = torch.nn.functional.cross_entropy(self.model(b["input_ids"], b["attention_mask"]), b["labels"])
        with record_function("3_backward"):
            loss.backward()
        with record_function("4_optimizer"):
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)


def epoch_time(model, loader, device, epochs: int = 2) -> float:
    """Среднее время эпохи обучения (последние эпохи; первая — прогрев и старт воркеров)."""
    step = Step(model, loader, device)
    ts = []
    for _ in range(epochs + 1):
        t = time.perf_counter()
        for _ in range(len(loader)):
            step()
        sync(device)
        ts.append(time.perf_counter() - t)
    return sum(ts[1:]) / epochs


def label_table(prof) -> None:
    ka = {e.key: e for e in prof.key_averages()}
    total = sum(ka[k].cpu_time_total for k in ("1_data", "2_forward", "3_backward", "4_optimizer") if k in ka)
    for k in ("1_data", "2_forward", "3_backward", "4_optimizer"):
        if k in ka:
            e = ka[k]
            print(f"   {k:<12} {e.cpu_time_total / e.count / 1e3:8.2f} мс/шаг  {e.cpu_time_total / total:6.1%}")


def main() -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(min(8, torch.get_num_threads()))
    dev = torch.device("cpu")
    xtr, ytr = load_prepared("train")
    vocab = Vocab.build(xtr)
    shutil.rmtree(PROF, ignore_errors=True)

    print("== 1. Наивный конвейер под профилировщиком (CPU, Transformer small) ==")
    seed_everything(18)
    naive = make_loader(vocab, xtr, ytr, pretokenize=False, pad_to=128)
    prof = profile_steps(Step(build_model("transformer", len(vocab)), naive, dev), PROF / "naive", dev,
                         wait=1, warmup=2, active=6)
    print("топ-10 операций по собственному времени CPU:")
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=10, max_name_column_width=38))
    print("время по фазам шага (record_function):")
    label_table(prof)
    shapes = [e for e in prof.key_averages(group_by_input_shape=True) if e.key == "aten::bmm"]
    if shapes:
        print(f"формы входа aten::bmm (attention): {shapes[0].input_shapes}")

    print("\n== 2. Узкое место в данных: токенизация в __getitem__ ==")
    ds_slow = IntentDataset(xtr, ytr, vocab, 128, pretokenize=False)
    t = time.perf_counter()
    for i in range(len(ds_slow)):
        ds_slow[i]
    slow = time.perf_counter() - t
    t = time.perf_counter()
    ds_fast = IntentDataset(xtr, ytr, vocab, 128, pretokenize=True)
    pre = time.perf_counter() - t
    t = time.perf_counter()
    for i in range(len(ds_fast)):
        ds_fast[i]
    fast = time.perf_counter() - t
    print(f"проход по датасету: с токенизацией {slow * 1e3:.0f} мс/эпоху; предтокенизация один раз {pre * 1e3:.0f} мс, "
          f"затем {fast * 1e3:.1f} мс/эпоху")

    print("\n== 3. Чиним по одному и меряем эпоху обучения ==")
    configs = [
        ("наивный: токенизация в getitem + паддинг до 128", dict(pretokenize=False, pad_to=128)),
        ("+ предтокенизация", dict(pretokenize=True, pad_to=128)),
        ("+ динамический паддинг", dict(pretokenize=True, pad_to=None)),
        ("+ динамический паддинг, num_workers=2 (spawn)", dict(pretokenize=True, pad_to=None, num_workers=2)),
    ]
    base = None
    for name, kw in configs:
        seed_everything(18)
        loader = make_loader(vocab, xtr, ytr, **kw)
        b = next(iter(loader))
        et = epoch_time(build_model("transformer", len(vocab)), loader, dev)
        base = base or et
        print(f"{name:<48} батч {tuple(b['input_ids'].shape)!s:<10} эпоха {et:5.2f} с  ×{base / et:4.2f}", flush=True)
        del loader

    print("\n== 4. Профиль после исправлений ==")
    seed_everything(18)
    fixed = make_loader(vocab, xtr, ytr, pretokenize=True, pad_to=None)
    prof2 = profile_steps(Step(build_model("transformer", len(vocab)), fixed, dev), PROF / "fixed", dev,
                          wait=1, warmup=2, active=6)
    label_table(prof2)
    traces = sorted(p.name for p in PROF.rglob("*.json"))
    print(f"трассы: {len(traces)} файла в {PROF}/ (naive, fixed) — например {traces[0] if traces else '—'}")
    print(f"\nвремя лабы: {time.perf_counter() - t0:.0f} с")


if __name__ == "__main__":
    main()
