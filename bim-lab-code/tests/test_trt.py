"""Тесты гл. 21: замеры, формат результатов, Benchmark Report, профили TensorRT, калибровка, метрики ранжирования.
Без GPU и без загрузки больших моделей (токенизатор реранкера — только если уже в кэше/в runs)."""
import json
from pathlib import Path

import numpy as np
import pytest

from bimai.trt.bench import BenchRow, load_rows, measure, pct, save_rows
from bimai.trt.engine import E5_PROFILE, RERANK_PROFILE, profile_to_trtexec, trt_version
from bimai.trt.evalrank import rank_metrics
from bimai.trt.ort import LEVELS, provider_list
from bimai.trt.quant import PairCalibrationReader
from bimai.trt.report import render


def test_pct_matches_numpy():
    xs = list(np.random.default_rng(0).random(101))
    for p in (50, 95, 99):
        assert pct(xs, p) == pytest.approx(np.percentile(xs, p))


def test_measure_and_roundtrip(tmp_path):
    calls = []
    row = measure(lambda: calls.append(1), backend="x", model="m", precision="fp32", batch=4, seq_len=8,
                  warmup=2, iters=5)
    assert len(calls) == 7 and row.p50_ms >= 0 and row.throughput > 0
    p = save_rows([row], tmp_path / "r.json")
    save_rows([row.to_dict()], p, append=True)
    rows = load_rows([tmp_path])
    assert len(rows) == 2 and rows[0]["backend"] == "x" and rows[0]["source_file"] == "r.json"


def _row(backend, precision, p50, mrr=None, batch=20, seq=128, **acc):
    a = {"mrr": mrr, **acc} if mrr is not None else {}
    return BenchRow(backend=backend, model="reranker", precision=precision, batch=batch, seq_len=seq, p50_ms=p50,
                    p95_ms=p50 * 1.2, mean_ms=p50, throughput=batch / p50 * 1000, accuracy=a).to_dict()


def test_report_speedup_delta_and_missing_gpu():
    rows = [_row("pytorch-eager-sdpa", "fp32", 100.0), _row("ort-cpu", "fp32", 120.0, 0.85),
            _row("ort-coreml-static", "fp32", 40.0), _row("ort-cpu", "int8-dyn", 130.0, 0.80, top1_agree=0.8),
            _row("ort-cpu", "fp32", 30.0, batch=1, seq=128)]
    md = render(rows, title="t")
    assert "batch 20 × seq 128" in md
    assert "| ort-coreml-static | fp32 |" in md and "2.50×" in md          # 100 / 40
    assert "-0.050" in md                                                  # ΔMRR int8 к fp32
    assert "Ещё не измерено" in md and "| trt | fp16 |" in md


def test_trtexec_flags_from_profile():
    flags = profile_to_trtexec(RERANK_PROFILE)
    assert flags[0] == "--minShapes=input_ids:1x8,attention_mask:1x8"
    assert flags[1] == "--optShapes=input_ids:20x128,attention_mask:20x128"
    assert flags[2] == "--maxShapes=input_ids:64x512,attention_mask:64x512"
    for prof in (RERANK_PROFILE, E5_PROFILE):                              # min ≤ opt ≤ max по каждой оси
        for mn, opt, mx in prof.values():
            assert all(a <= b <= c for a, b, c in zip(mn, opt, mx))


def test_tensorrt_absent_on_mac_is_handled():
    v = trt_version()
    assert v is None or v.split(".")[0].isdigit()


def test_provider_lists():
    assert provider_list("cpu") == ["CPUExecutionProvider"]
    cm = provider_list("coreml", cache_dir="/tmp/x")
    assert cm[0][0] == "CoreMLExecutionProvider" and cm[0][1]["ModelFormat"] == "MLProgram" and cm[-1] == "CPUExecutionProvider"
    trt = provider_list("trt", fp16=True, profile={"input_ids": ("1x8", "20x128", "64x512")})
    name, opts = trt[0]
    assert name == "TensorrtExecutionProvider" and opts["trt_fp16_enable"] is True
    assert opts["trt_profile_opt_shapes"] == "input_ids:20x128"
    assert [p if isinstance(p, str) else p[0] for p in trt[1:]] == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert set(LEVELS) == {"disable", "basic", "extended", "all"}
    with pytest.raises(ValueError):
        provider_list("tpu")


class _FakeTok:
    """Токенизатор-заглушка: длина = число слов вопроса + пункта + 4 служебных токена."""

    def __call__(self, qs, ts, return_tensors="np", padding="longest", truncation=None, max_length=512):
        lens = [min(len(q.split()) + len(t.split()) + 4, max_length) for q, t in zip(qs, ts)]
        L = max_length if padding == "max_length" else max(lens)
        ids = np.ones((len(qs), L), np.int64)
        mask = np.zeros((len(qs), L), np.int64)
        for i, n in enumerate(lens):
            ids[i, :n], mask[i, :n] = 5, 1
        return {"input_ids": ids, "attention_mask": mask}


def test_calibration_reader(tmp_path):
    pairs = [("снег", "слово " * k) for k in range(1, 20)]
    r = PairCalibrationReader(_FakeTok(), pairs, batch=8)
    shapes = []
    while (b := r.get_next()) is not None:
        shapes.append(b["input_ids"].shape)
    assert [s[0] for s in shapes] == [8, 8, 3] and len({s[1] for s in shapes}) == 3   # длины разные
    r.rewind()
    assert r.get_next() is not None
    fixed = PairCalibrationReader(_FakeTok(), pairs, batch=8, pad_to=32)
    assert {b["input_ids"].shape[1] for b in fixed._batches} == {32}
    d = np.load(r.to_npz(tmp_path / "c.npz"))
    assert d["input_ids"].shape[0] == 19 and d["input_ids"].shape == d["attention_mask"].shape


def test_rank_metrics_and_agreement():
    cands = [{"gold": ["a"], "cands": [{"chunk_id": x} for x in "bac"]},
             {"gold": ["c"], "cands": [{"chunk_id": x} for x in "abc"]}]
    base = rank_metrics(cands, None)                                       # исходный порядок
    assert base["mrr"] == pytest.approx((1 / 2 + 1 / 3) / 2)
    ref = [np.array([0.1, 0.9, 0.0]), np.array([0.0, 0.1, 0.9])]          # эталон ставит золото первым
    m = rank_metrics(cands, ref, ref)
    assert m["mrr"] == 1.0 and m["top1_agree"] == 1.0 and m["kendall_tau"] == pytest.approx(1.0)
    noisy = [ref[0] + np.array([0.0, 0.0, 0.95]), ref[1]]
    m2 = rank_metrics(cands, noisy, ref)
    assert m2["top1_agree"] == 0.5 and m2["max_abs_diff"] == pytest.approx(0.95)


TOK_DIR = Path("runs/ch21/onnx")


@pytest.mark.skipif(not (TOK_DIR / "tokenizer.json").exists(), reason="нет токенизатора из лабы 21.1")
def test_encode_pairs_shapes_and_truncation():
    from transformers import AutoTokenizer

    from bimai.trt.export import encode_pairs

    tok = AutoTokenizer.from_pretrained(str(TOK_DIR))
    f = encode_pairs(tok, "снеговая нагрузка", ["короткий пункт", "очень длинный " * 400])
    assert f["input_ids"].dtype == np.int64 and f["input_ids"].shape == (2, 512)
    assert f["attention_mask"][0].sum() < 20 and f["attention_mask"][1].sum() == 512
    g = encode_pairs(tok, "q", ["a"], padding="max_length", pad_to=64)
    assert g["input_ids"].shape == (1, 64)


@pytest.mark.skipif(not (TOK_DIR / "reranker.fp32.onnx").exists(), reason="нет ONNX из лабы 21.1")
def test_onnx_graph_contract():
    from bimai.trt.export import validate_onnx

    info = validate_onnx(TOK_DIR / "reranker.fp32.onnx")
    assert info["inputs"] == {"input_ids": ["batch", "seq"], "attention_mask": ["batch", "seq"]}
    assert info["outputs"] == {"logits": ["batch", 1]}
    assert info["opsets"]["ai.onnx"] == 18 and 100 < info["params_m"] < 130
    json.dumps(info)
