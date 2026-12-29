# ch21/lab21_3a_modelopt.py
"""Лаб 21.3, шаг A. Подготовка ONNX под TensorRT 11 (strongly typed): FP16 через ModelOpt AutoCast,
INT8 / FP8 через ModelOpt PTQ (Q/DQ-узлы, калибровка max). Запускается там, где установлен nvidia-modelopt:
на Mac в отдельном venv (калибровка на CPU через ONNX Runtime) или в облачном контейнере.

    # на Mac (один раз): калибровочные данные из корпуса норм — основным venv курса
    python ch21/lab21_3a_modelopt.py --make-calib
    # ModelOpt — в отдельном venv (у него свои версии onnx/onnxruntime):
    uv venv -p 3.12 ~/venvs/modelopt && uv pip install --python ~/venvs/modelopt/bin/python "nvidia-modelopt[onnx]"
    ~/venvs/modelopt/bin/python ch21/lab21_3a_modelopt.py --modes fp16,int8,fp8
    # точность получившихся ONNX — ONNX Runtime на CPU (симуляция: скорость здесь не показательна)
    python ch21/lab21_3a_modelopt.py --eval
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

ONNX_DIR = Path("runs/ch21/onnx")
FP32 = ONNX_DIR / "reranker.fp32.onnx"
CALIB = ONNX_DIR / "calib.npz"

ap = argparse.ArgumentParser()
ap.add_argument("--make-calib", action="store_true", help="записать calib.npz (нужен основной venv курса)")
ap.add_argument("--modes", default="fp16,int8", help="fp16,int8,fp8")
ap.add_argument("--eval", action="store_true", help="MRR и согласие с FP32 на ORT CPU (основной venv)")
ap.add_argument("--pairs", type=int, default=64)
ap.add_argument("--seq", type=int, default=256)
a = ap.parse_args()

if a.make_calib:
    from transformers import AutoTokenizer

    from bimai.trt.quant import PairCalibrationReader, calib_pairs

    tok = AutoTokenizer.from_pretrained(str(ONNX_DIR))
    path = PairCalibrationReader(tok, calib_pairs(a.pairs, seed=1), pad_to=a.seq).to_npz(CALIB)
    d = np.load(path)
    print(f"калибровка: {path} {[(k, d[k].shape) for k in d.files]} — пары из корпуса, не из эталона")
    sys.exit(0)

if a.eval:
    from bimai.trt.evalrank import load_candidates, rank_metrics, score_all
    from bimai.trt.ort import OrtReranker

    cands = load_candidates()
    d = np.load("runs/ch21/ref_scores.npz")
    ref = [d[f"arr_{i}"] for i in range(len(d.files))]
    print(f"{'ONNX':24} {'МБ':>4} {'MRR':>6} {'R@1':>6} {'top1=':>6} {'τ':>6} {'max|Δ|':>7}  (ORT CPU, симуляция точности)")
    for mode in a.modes.split(","):
        path = ONNX_DIR / f"reranker.{mode}.mo.onnx"
        try:
            # INT8 от ModelOpt: масштабы Q/DQ в FP16; слияние ORT в QLinearMatMul их не принимает →
            # для симуляции точности отключаем оптимизации графа (TensorRT такую модель понимает напрямую)
            rr = OrtReranker(path, ONNX_DIR, threads=8, level="disable" if mode == "int8" else "all")
            m = rank_metrics(cands, score_all(cands, rr.score), ref)
            print(f"{path.name:24} {path.stat().st_size / 1e6:4.0f} {m['mrr']:6.3f} {m['recall@1']:6.3f} "
                  f"{m['top1_agree']:6.2f} {m['kendall_tau']:6.3f} {m['max_abs_diff']:7.3f}")
        except Exception as e:                                       # noqa: BLE001
            print(f"{path.name:24} ORT CPU не исполняет: {str(e).splitlines()[0][:110]}")
    sys.exit(0)

import onnx  # noqa: E402

import modelopt  # noqa: E402

print(f"ModelOpt {modelopt.__version__}, onnx {onnx.__version__}")
calib = {k: v for k, v in np.load(CALIB).items()}
for mode in a.modes.split(","):
    out = ONNX_DIR / f"reranker.{mode}.mo.onnx"
    t0 = time.perf_counter()
    if mode == "fp16":
        from modelopt.onnx.autocast import convert_to_mixed_precision

        # keep_io_types: входы int64 и выход float32 как у FP32-модели — клиенты и Triton-конфиг не меняются.
        # Узлы, чьи выходы по калибровке выходят за data_max (переполнение FP16), остаются в FP32.
        model = convert_to_mixed_precision(onnx_path=str(FP32), low_precision_type="fp16", keep_io_types=True,
                                           providers=["cpu"])
        onnx.save(model, str(out))
    else:
        import modelopt.onnx.quantization as moq

        moq.quantize(onnx_path=str(FP32), quantize_mode=mode, calibration_data=calib, calibration_method="max",
                     calibration_eps=["cpu"],         # в облаке: ["cuda:0", "cpu"] — калибровка быстрее
                     output_path=str(out))
    m = onnx.load(str(out), load_external_data=False)
    ops = {}
    for n in m.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    print(f"{mode:5} → {out.name}: {time.perf_counter() - t0:5.1f} с, {out.stat().st_size / 1e6:4.0f} МБ, "
          f"opset {m.opset_import[0].version}, Q/DQ {ops.get('QuantizeLinear', 0)}/{ops.get('DequantizeLinear', 0)}, "
          f"Cast {ops.get('Cast', 0)}")
