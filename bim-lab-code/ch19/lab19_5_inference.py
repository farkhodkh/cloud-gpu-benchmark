"""Лаб 19.5. Подготовка к инференсу: pipeline(), пакетный инференс, экспорт в ONNX (torch.onnx, dynamo),
паритет логитов, INT8 (ONNX Runtime и torchao), план публикации на Hub (сухой прогон).

    python ch19/lab19_5_inference.py          # нужен runs/ch19/intent-classifier (лаба 19.4)
"""
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.hf import CLASSIFIER_DIR, RUNS, quiet  # noqa: E402
from bimai.hf.infer import (IntentClassifierHF, IntentClassifierORT, export_onnx, quantize_dynamic_int8,  # noqa: E402
                            softmax)

ONNX_DIR = RUNS / "onnx"
REQ = ["Сколько стоит однушка в Казани?", "Проверь фундамент 2×2 м, N = 1500 кН, суглинок",
       "Что входит в раздел АР?", "Спроектируй 9-этажный жилой дом в Казани, 36 на 14 м", "ну это самое, про дом"]


def bench(fn, texts, bs: int, repeat: int = 3) -> float:
    """мс на запрос при пакете bs (лучшее из repeat)."""
    best = 1e9
    for _ in range(repeat):
        t0 = time.perf_counter()
        for i in range(0, len(texts), bs):
            fn(texts[i:i + bs])
        best = min(best, (time.perf_counter() - t0) / len(texts) * 1000)
    return best


def macro_f1(logits, y) -> float:
    from sklearn.metrics import f1_score
    return f1_score(y, logits.argmax(-1), average="macro")


def main() -> None:
    quiet()
    import numpy as np
    import torch

    from bimai.hf.data import load_intents
    if not (CLASSIFIER_DIR / "model.safetensors").exists():
        raise SystemExit("нет runs/ch19/intent-classifier — сначала python ch19/lab19_4_finetune.py")
    torch.set_num_threads(4)
    test = load_intents()["test"]
    texts, y = list(test["text"]), np.array(list(test["label"]))

    print("== 1. pipeline(): самый короткий путь от папки до ответа ==")
    from transformers import pipeline
    clf = pipeline("text-classification", model=str(CLASSIFIER_DIR), device="cpu")
    for r, q in zip(clf(REQ), REQ):
        print(f"  {q[:52]:<52} → {r['label']:<22} {r['score']:.3f}")
    top = clf(REQ[-1], top_k=3)
    print("  top_k=3 для неуверенного запроса:", [(d["label"], round(d["score"], 3)) for d in top])

    print("\n== 2. Пакетный инференс: мс на запрос (PyTorch, CPU, 4 потока) ==")
    hf = IntentClassifierHF(CLASSIFIER_DIR)
    for bs in (1, 8, 32, 128):
        print(f"  batch {bs:>3}: {bench(hf.logits, texts, bs):6.2f} мс/запрос")
    t0 = time.perf_counter(); clf(texts, batch_size=32); t_pipe = (time.perf_counter() - t0) / len(texts) * 1000
    print(f"  pipeline(batch_size=32): {t_pipe:.2f} мс/запрос (+ постобработка в Python)")

    print("\n== 3. Экспорт в ONNX: torch.onnx.export(dynamo=True) ==")
    shutil.rmtree(ONNX_DIR, ignore_errors=True)
    t0 = time.perf_counter()
    path = export_onnx(CLASSIFIER_DIR, ONNX_DIR)
    print(f"  {path.relative_to(RUNS.parent.parent)}: {path.stat().st_size / 1e6:.1f} МБ за {time.perf_counter() - t0:.1f} с")
    import onnx
    m = onnx.load(str(path))
    io = lambda vs: [(v.name, [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim]) for v in vs]  # noqa: E731
    print(f"  opset {m.opset_import[0].version}, узлов {len(m.graph.node)}; входы {io(m.graph.input)}; выходы {io(m.graph.output)}")
    print("  рядом:", sorted(p.name for p in ONNX_DIR.iterdir()))

    print("\n== 4. Паритет логитов и INT8: PyTorch ↔ ONNX Runtime ↔ torchao (весь test, 253 запроса) ==")
    ref = hf.logits(texts)
    variants = {"PyTorch fp32": (hf, ref)}
    ort32 = IntentClassifierORT(path, threads=4)
    variants["ORT fp32"] = (ort32, ort32.logits(texts))
    q1 = quantize_dynamic_int8(path, ("MatMul",), suffix="int8-matmul")
    q2 = quantize_dynamic_int8(path, ("MatMul", "Gather"), suffix="int8-all")
    for name, p in (("ORT int8 MatMul", q1), ("ORT int8 MatMul+Gather", q2)):
        c = IntentClassifierORT(p, tokenizer_dir=ONNX_DIR, threads=4)
        variants[name] = (c, c.logits(texts))

    try:
        from torchao.quantization import Int8WeightOnlyConfig
        from transformers import AutoModelForSequenceClassification, TorchAoConfig
        qa = IntentClassifierHF(CLASSIFIER_DIR)
        qa.model = AutoModelForSequenceClassification.from_pretrained(
            str(CLASSIFIER_DIR), device_map="cpu", quantization_config=TorchAoConfig(quant_type=Int8WeightOnlyConfig())).eval()
        print(f"  torchao int8 weight-only: тип весов Linear: {type(qa.model.bert.encoder.layer[0].attention.self.query.weight).__name__}; "
              "эмбеддинги не квантуются (include_input_output_embeddings=False)")
        variants["torchao int8 w-only"] = (qa, qa.logits(texts))
    except ImportError:
        print("  torchao не установлен: uv pip install torchao==0.18.0 — пропускаем")

    print(f"\n{'вариант':<24}{'размер МБ':>10}{'max|Δ|':>9}{'argmax=':>9}{'macro-F1':>10}{'мс/зап b1':>11}{'b32':>7}")
    sizes = {"PyTorch fp32": (CLASSIFIER_DIR / "model.safetensors").stat().st_size, "ORT fp32": path.stat().st_size,
             "ORT int8 MatMul": q1.stat().st_size, "ORT int8 MatMul+Gather": q2.stat().st_size}
    for name, (obj, lg) in variants.items():
        size = f"{sizes[name] / 1e6:.1f}" if name in sizes else "—"
        print(f"{name:<24}{size:>10}{np.abs(lg - ref).max():>9.4f}{(lg.argmax(-1) == ref.argmax(-1)).mean():>9.1%}"
              f"{macro_f1(lg, y):>10.4f}{bench(obj.logits, texts[:64], 1):>11.2f}{bench(obj.logits, texts, 32):>7.2f}")
    p_ref, p_q = softmax(ref), softmax(variants["ORT int8 MatMul+Gather"][1])
    print(f"макс. сдвиг уверенности (int8 MatMul+Gather): {np.abs(p_ref - p_q).max():.4f} — порог маршрутизатора 0.5")

    print("\n== 5. Публикация на Hub: только план (в сеть не ходим) ==")
    from bimai.hf.publish import main as publish_main
    publish_main([str(CLASSIFIER_DIR), "--repo", "your-org/normabim-intent-rubert-tiny2", "--tag", "v1.0.0"])


if __name__ == "__main__":
    main()
