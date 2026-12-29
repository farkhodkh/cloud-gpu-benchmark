"""Лаб 19.4. Дообучение rubert-tiny2 под намерения: Trainer → тот же рецепт на Accelerate → сохранение
(safetensors, токенизатор, метки, карточка из реальных метрик) → перезагрузка и проверка логитов.

    python ch19/lab19_4_finetune.py                 # CPU, ~3 мин на M4 Pro
    python ch19/lab19_4_finetune.py --device mps    # Apple GPU (результат может отличаться в 3-м знаке)

Результат — runs/ch19/intent-classifier/ (контракт для гл. 20–22 и Capstone).
"""
import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.ds.schema import INTENTS  # noqa: E402
from bimai.hf import CH17_BASELINE_MACRO_F1, CLASSIFIER_DIR, RUNS, quiet  # noqa: E402
from bimai.hf.train import (TrainConfig, evaluate_split, predict_logits, save_classifier, train_accelerate,  # noqa: E402
                            train_trainer)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    a = ap.parse_args()
    quiet()
    import numpy as np
    import torch
    from sklearn.metrics import classification_report

    cfg = TrainConfig(device=a.device)
    t_all = time.perf_counter()

    print("== 1. Trainer: eval/save по эпохам, лучший чекпойнт по macro-F1, ранняя остановка, TensorBoard ==")
    shutil.rmtree(CLASSIFIER_DIR.parent / f"{CLASSIFIER_DIR.name}-checkpoints", ignore_errors=True)
    model, tok, dsd, best = train_trainer(cfg, CLASSIFIER_DIR, report_to="tensorboard")
    print(f"лучший чекпойнт: {best['best_checkpoint']} (val macro-F1 {best['best_val_macro_f1']:.4f}), "
          f"эпох {best['epochs_run']:.0f}, {best['train_seconds']} с")
    test = evaluate_split(model, tok, dsd["test"])
    print(f"\nTEST: macro-F1 {test['macro_f1']:.4f}, accuracy {test['accuracy']:.4f}  "
          f"(гл. 17 TF-IDF+LogReg: {CH17_BASELINE_MACRO_F1}, 0.874)")
    print(f"  hand   n={test['hand_n']:>3} accuracy {test['hand_accuracy']:.3f}   (гл. 17: 0.859)")
    print(f"  corpus n={test['corpus_n']:>3} accuracy {test['corpus_accuracy']:.3f}   (гл. 17: 0.926)")
    y = np.array(list(dsd["test"]["label"]))
    print(classification_report(y, test["_logits"].argmax(-1), target_names=list(INTENTS), digits=3))

    print("== 2. Метрики: evaluate против sklearn ==")
    import evaluate
    f1 = evaluate.load("f1").compute(predictions=test["_logits"].argmax(-1), references=y, average="macro")["f1"]
    print(f"evaluate.load('f1') macro: {f1:.6f}   sklearn f1_score macro: {test['macro_f1']:.6f}   "
          f"совпадают: {abs(f1 - test['macro_f1']) < 1e-12}")

    print("\n== 3. Сохранение артефакта ==")
    shutil.rmtree(CLASSIFIER_DIR, ignore_errors=True)
    metrics = {**best, **{f"test_{k}": v for k, v in test.items() if not k.startswith("_")}}
    save_classifier(model, tok, CLASSIFIER_DIR, cfg, metrics, dsd=dsd, extra={"loop": "trainer"})
    for p in sorted(CLASSIFIER_DIR.iterdir()):
        print(f"  {p.name:<24} {p.stat().st_size / 1e6:8.2f} МБ")
    tb = sorted((CLASSIFIER_DIR.parent / f"{CLASSIFIER_DIR.name}-checkpoints" / "runs").glob("*"))
    print(f"TensorBoard: {len(tb)} запуск(а) в …/{CLASSIFIER_DIR.name}-checkpoints/runs "
          f"(tensorboard --logdir runs/ch19/{CLASSIFIER_DIR.name}-checkpoints/runs)")

    print("\n== 4. Перезагрузка: те же логиты? ==")
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    texts = list(dsd["test"]["text"])
    ref = predict_logits(model.cpu(), tok, texts)
    model2 = AutoModelForSequenceClassification.from_pretrained(CLASSIFIER_DIR)
    tok2 = AutoTokenizer.from_pretrained(CLASSIFIER_DIR)
    got = predict_logits(model2, tok2, texts)
    print(f"max |Δlogit| = {np.abs(ref - got).max():.2e}; побитово равны: {np.array_equal(ref, got)}; "
          f"id2label[3] = {model2.config.id2label[3]!r}")

    print("\n== 5. safetensors против pickle, шардирование ==")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        torch.save(model2.state_dict(), tmp / "pytorch_model.bin")             # pickle-формат
        t0 = time.perf_counter(); torch.load(tmp / "pytorch_model.bin", weights_only=True); t_pt = time.perf_counter() - t0
        from safetensors.torch import load_file
        t0 = time.perf_counter(); load_file(CLASSIFIER_DIR / "model.safetensors"); t_st = time.perf_counter() - t0
        print(f"torch.load(weights_only=True): {t_pt * 1000:.0f} мс; safetensors.load_file: {t_st * 1000:.0f} мс")
        model2.save_pretrained(tmp / "sharded", max_shard_size="40MB")
        files = sorted(p.name for p in (tmp / "sharded").iterdir())
        idx = json.loads((tmp / "sharded" / "model.safetensors.index.json").read_text())
        print(f"max_shard_size='40MB' → {files}")
        print(f"  индекс: {len(idx['weight_map'])} тензоров → {len(set(idx['weight_map'].values()))} файла; "
              f"total_size={idx['metadata']['total_size'] / 1e6:.1f} МБ")
        m3 = AutoModelForSequenceClassification.from_pretrained(tmp / "sharded")
        print("  шардированная модель грузится тем же from_pretrained, логиты равны:",
              np.array_equal(predict_logits(m3, tok2, texts[:16]), predict_logits(model2, tok2, texts[:16])))

    print("\n== 6. Тот же рецепт — свой цикл на Accelerate ==")
    model_a, tok_a, _, best_a = train_accelerate(cfg)
    test_a = evaluate_split(model_a, tok_a, dsd["test"])
    agree = (test_a["_logits"].argmax(-1) == test["_logits"].argmax(-1)).mean()
    print(f"Accelerate: лучшая эпоха {best_a['best_epoch']}, val {best_a['best_val_macro_f1']:.4f}, "
          f"{best_a['train_seconds']} с; TEST macro-F1 {test_a['macro_f1']:.4f}, accuracy {test_a['accuracy']:.4f}")
    print(f"Trainer:    TEST macro-F1 {test['macro_f1']:.4f}; совпадение предсказаний двух моделей на test: {agree:.1%}")
    out_a = RUNS / "intent-classifier-accelerate"
    shutil.rmtree(out_a, ignore_errors=True)
    save_classifier(model_a, tok_a, out_a, cfg, {**best_a, **{f"test_{k}": v for k, v in test_a.items()
                                                             if not k.startswith("_")}}, dsd=dsd,
                    extra={"loop": "accelerate"})
    print(f"сохранено: {out_a.relative_to(RUNS.parent.parent)} (для сравнения; контракт — {CLASSIFIER_DIR.name})")

    print("\n== 7. Карточка модели (README.md, из metrics.json) ==")
    card = (CLASSIFIER_DIR / "README.md").read_text(encoding="utf-8")
    head = card.split("---")[1].strip().splitlines()
    print("\n".join("  " + line for line in head[:8] + ["  …"] + [line for line in head if "value:" in line]))
    print(f"\nвсего {time.perf_counter() - t_all:.0f} с")


if __name__ == "__main__":
    main()
