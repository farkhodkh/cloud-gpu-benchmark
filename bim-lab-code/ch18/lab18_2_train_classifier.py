# ch18/lab18_2_train_classifier.py
"""Лаба 18.2. Свой Dataset/DataLoader, нейросеть с нуля и обучение классификатора намерений на CPU/MPS.

Шаги:
 1) словарь «слово + триграммы» только по train, покрытие ручного теста, один батч глазами;
 2) три модели с нуля одним Trainer'ом: bag-of-ngrams (CPU), BiGRU (CPU), Transformer-энкодер (MPS/CUDA/CPU);
    TensorBoard-логи в runs/ch18/tb/<модель>, ранняя остановка, best.pt;
 3) голова MLP над замороженными e5-small (гл. 04);
 4) абляция токенизатора: триграммы для всех слов (always) против только для незнакомых (oov);
 5) честное сравнение на ручном тесте гл. 17 с TF-IDF + LogReg (runs/ch17/intent_clf.skops);
 6) сохранение лучшей модели для Capstone: runs/ch18/intent_transformer/ (safetensors + vocab + config).

    python ch18/lab18_2_train_classifier.py         # ~3–5 мин на Mac M4 Pro
    tensorboard --logdir runs/ch18/tb               # кривые обучения: http://localhost:6006
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")          # e5-small уже в кэше после гл. 04
warnings.filterwarnings("ignore", category=FutureWarning)

from bimai.dl.data import (EmbeddingDataset, EpochShuffleSampler, e5_features, label_names,  # noqa: E402
                           load_prepared, make_intent_loaders)
from bimai.dl.infer import TorchIntentRouter, save_model_dir  # noqa: E402
from bimai.dl.models import MLPHead, build_model, count_parameters  # noqa: E402
from bimai.dl.train import Trainer, TrainConfig, macro_f1, resolve_device, seed_everything  # noqa: E402

OUT = Path("runs/ch18")
LABELS = label_names()
C = len(LABELS)


def per_class_f1(y, p) -> list[float]:
    res = []
    for c in range(C):
        tp = ((p == c) & (y == c)).sum()
        res.append(2 * tp / max(1, (p == c).sum() + (y == c).sum()))
    return res


def run_model(name: str, device: str, epochs: int, lr: float, arch_kwargs: dict, loaders, vocab) -> dict:
    seed_everything(18)
    model = build_model(name, len(vocab), C, **arch_kwargs)
    tb, ck = OUT / "tb" / name, OUT / "ckpt" / name
    shutil.rmtree(tb, ignore_errors=True)
    cfg = TrainConfig(epochs=epochs, lr=lr, device=device, log_dir=str(tb), ckpt_dir=str(ck),
                      early_stop_patience=4, verbose=False)
    tr = Trainer(model, cfg, loaders["train"], loaders["val"])
    t = time.perf_counter()
    hist = tr.fit()
    wall = time.perf_counter() - t
    best_epoch = max(hist, key=lambda r: r["val_macro_f1"])["epoch"]
    tr.load_checkpoint(ck / "best.pt", restore_rng=False)       # тестируем лучшую по val эпоху, а не последнюю
    te = tr.evaluate(loaders["test"])
    print(f"{name:<12} {device:<4} params {count_parameters(model):>8,}  эпох {len(hist):>2} (лучшая {best_epoch:>2})  "
          f"{wall:5.1f} с  {np.mean([r['samples_per_s'] for r in hist]):6.0f} пр/с  "
          f"val F1 {tr.best:.3f}  test F1 {te['macro_f1']:.3f}  acc {te['accuracy']:.3f}", flush=True)
    return {"name": name, "device": device, "model": tr.raw_model, "test": te, "val_f1": tr.best,
            "params": count_parameters(model), "wall_s": wall, "history": hist, "arch_kwargs": arch_kwargs}


def main() -> None:
    t0 = time.perf_counter()
    dev = str(resolve_device())
    print("== 1. Данные: словарь, покрытие, батч ==")
    vocab, L = make_intent_loaders(batch_size=32)
    words = sum(1 for s in vocab.itos if not s.startswith("#") and not s.startswith("<"))
    print(f"словарь {len(vocab)}: служебных 3, слов {words}, триграмм {len(vocab) - 3 - words} (построен только по train)")
    te_texts = L["test"].dataset.texts
    cov = vocab.coverage(te_texts)
    print(f"слова ручного теста: целиком в словаре {cov['word']:.1%}, только через триграммы {cov['ngrams']:.1%}, "
          f"<unk> {cov['unk']:.1%}")
    s = "Подбери ширину ленточного фундамента, нагрузка 350 кН/м"
    ids = vocab.encode(s)
    print(f"'{s}' → {len(ids)} индексов; первые 12 токенов: {[vocab.itos[i] for i in ids[:12]]}")
    b = next(iter(L["train"]))
    lens = b["attention_mask"].sum(1)
    print(f"батч: input_ids {tuple(b['input_ids'].shape)} {b['input_ids'].dtype}, attention_mask {b['attention_mask'].dtype}, "
          f"labels {tuple(b['labels'].shape)}; длины в батче {lens.min().item()}…{lens.max().item()} "
          f"(динамический паддинг до максимума батча)")
    print(f"классы train: {np.bincount(L['train'].dataset.labels, minlength=C).tolist()}  ({', '.join(LABELS)})")

    print(f"\n== 2. Модели с нуля (устройство auto = {dev}) ==")
    results = [
        run_model("bag", "cpu", 30, 5e-3, {"token_dropout": 0.1}, L, vocab),
        run_model("bigru", "cpu", 12, 2e-3, {"token_dropout": 0.1}, L, vocab),
        run_model("transformer", dev, 15, 1e-3, {"token_dropout": 0.1}, L, vocab),
    ]

    print("\n== 3. MLP над замороженными e5-small ==")
    t = time.perf_counter()
    D = {s: load_prepared(s) for s in ("train", "val", "test")}
    X = {s: e5_features(D[s][0]) for s in D}
    print(f"эмбеддинги e5: train {X['train'].shape}, {time.perf_counter() - t:.1f} с (с кэшем runs/cache — мгновенно)")
    seed_everything(18)
    EL = {s: DataLoader(EmbeddingDataset(X[s], D[s][1]), batch_size=32 if s == "train" else 256,
                        sampler=EpochShuffleSampler(len(D[s][1]), 18, s == "train")) for s in D}
    head = MLPHead(X["train"].shape[1], C)
    shutil.rmtree(OUT / "tb" / "e5_mlp", ignore_errors=True)
    tr = Trainer(head, TrainConfig(epochs=20, lr=2e-3, device="cpu", log_dir=str(OUT / "tb" / "e5_mlp"),
                                   ckpt_dir=str(OUT / "ckpt" / "e5_mlp"), early_stop_patience=5, verbose=False),
                 EL["train"], EL["val"])
    t = time.perf_counter()
    tr.fit()
    tr.load_checkpoint(OUT / "ckpt" / "e5_mlp" / "best.pt", restore_rng=False)
    te = tr.evaluate(EL["test"])
    print(f"{'e5+MLP':<12} cpu  params {count_parameters(head):>8,} (+ 118M замороженных в e5)  {time.perf_counter() - t:5.1f} с  "
          f"val F1 {tr.best:.3f}  test F1 {te['macro_f1']:.3f}  acc {te['accuracy']:.3f}")
    results.append({"name": "e5_mlp", "test": te, "val_f1": tr.best, "params": count_parameters(head)})

    print("\n== 4. Абляция токенизатора (bag-of-ngrams, CPU) ==")
    for mode in ("oov", "always"):
        seed_everything(18)
        v2, L2 = make_intent_loaders(batch_size=32, mode=mode)
        avg = np.mean([len(x) for x in L2["train"].dataset.ids])
        m = build_model("bag", len(v2), C, token_dropout=0.1)
        tr2 = Trainer(m, TrainConfig(epochs=30, lr=5e-3, device="cpu", verbose=False,
                                     ckpt_dir=str(OUT / "ckpt" / f"abl_{mode}"), early_stop_patience=4),
                      L2["train"], L2["val"])
        tr2.fit()
        tr2.load_checkpoint(OUT / "ckpt" / f"abl_{mode}" / "best.pt", restore_rng=False)
        print(f"mode={mode:<6}: в среднем {avg:5.1f} токенов на фразу, val F1 {tr2.best:.3f}, "
              f"test F1 {tr2.evaluate(L2['test'])['macro_f1']:.3f}")

    print("\n== 5. Сравнение с базовой линией гл. 17 на одном и том же ручном тесте ==")
    from bimai.ds.router import IntentRouter
    yte = np.array(D["test"][1])
    skl = Path("runs/ch17/intent_clf.skops")
    rows = []
    if skl.exists():
        r = IntentRouter.load(skl)
        pred = np.array([LABELS.index(d.intent) for d in r.route_many(D["test"][0])])
        rows.append(("TF-IDF + LogReg (гл. 17)", macro_f1(yte, pred, C), float((pred == yte).mean()), pred))
    else:
        print("нет runs/ch17/intent_clf.skops — запустите лабу 17.4; берём число из главы 17: 0.867")
    for res in results:
        rows.append((res["name"], res["test"]["macro_f1"], res["test"]["accuracy"], res["test"]["y_pred"]))
    print(f"{'модель':<26}{'macro-F1':>9}{'acc':>7}   F1 по классам: " + " ".join(l[:6] for l in LABELS))
    for name, f1, acc, pred in rows:
        pc = per_class_f1(yte, pred)
        print(f"{name:<26}{f1:>9.3f}{acc:>7.3f}   " + " ".join(f"{x:6.2f}" for x in pc))
    n = len(yte)
    print(f"тест: {n} фраз; одна ошибка = {1 / n:.3f} accuracy — различия меньше ~0.02 лежат в пределах шума")

    print("\n== 6. Сохранение модели для Capstone ==")
    best = results[2]                                   # Transformer: основная модель главы (её экспортирует гл. 21)
    path = save_model_dir(OUT / "intent_transformer", best["model"], vocab, "transformer", best["arch_kwargs"],
                          LABELS, 128, {"test_macro_f1": round(best["test"]["macro_f1"], 4),
                                        "val_macro_f1": round(best["val_f1"], 4)})
    router = TorchIntentRouter.load(path)
    for q in ["Какая минимальная ширина эвакуационного выхода?", "Спроектируй школу на 600 мест в Казани",
              "Сколько будет стоить коробка склада 2000 м2?", "Посоветуй сериал на вечер"]:
        d = router.route(q)
        print(f"  {q[:45]:<45} → {d.intent:<22} {d.confidence:.2f} → {d.handler}")
    print(f"сохранено: {path}/ ({', '.join(sorted(p.name for p in path.iterdir()))})")
    (OUT / "lab18_2_results.json").write_text(json.dumps(
        {n: {"test_macro_f1": round(f, 4), "test_accuracy": round(a, 4)} for n, f, a, _ in rows},
        ensure_ascii=False, indent=1))
    print(f"\nвремя лабы: {time.perf_counter() - t0:.0f} с")


if __name__ == "__main__":
    main()
