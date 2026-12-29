"""Тесты гл. 11: калькулятор KV-cache, mock-сервер + бенчмарк, вспомогательные функции HFLocalLLM."""
import asyncio
import socket

import pytest
from pydantic import BaseModel

from bimai.infer.bench import format_table, pct, run_level
from bimai.infer.hf_local import HFLocalLLM, pick_device
from bimai.infer.kvcache import GB, max_concurrency, shape_from_config
from bimai.infer.mock_server import FakeEngine, create_app, start_in_thread

QWEN3_8B = {"num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
            "hidden_size": 4096, "max_position_embeddings": 40960}
HYBRID = {"text_config": {"num_hidden_layers": 64, "num_attention_heads": 24, "num_key_value_heads": 4,
                          "head_dim": 256, "hidden_size": 5120, "full_attention_interval": 4,
                          "linear_num_value_heads": 48, "linear_key_head_dim": 128, "linear_value_head_dim": 128}}


def test_kv_per_token_qwen3_8b():
    s = shape_from_config(QWEN3_8B, "q8", n_params=8_190_735_360)
    assert s.kv_bytes_per_token("bf16") == 2 * 36 * 8 * 128 * 2 == 147456
    assert s.kv_bytes_per_token("fp8") == 73728
    assert s.kv_cache_bytes(8192, batch=16) / GB == pytest.approx(18.0)
    assert s.weights_bytes("fp8") / GB == pytest.approx(7.63, abs=0.01)


def test_hybrid_layers_and_concurrency():
    s = shape_from_config(HYBRID, "h", n_params=27_000_000_000)
    assert (s.n_full_layers, s.n_linear_layers) == (16, 48)
    # состояние linear attention не зависит от длины контекста
    d1 = s.kv_cache_bytes(1000) - s.kv_cache_bytes(0)
    d2 = s.kv_cache_bytes(2000) - s.kv_cache_bytes(1000)
    assert d1 == pytest.approx(d2)
    assert max_concurrency(s, 24, weight_dtype="bf16") == 0                # 54 ГБ весов не влезут в 24 ГБ
    assert max_concurrency(s, 80, weight_dtype="fp8", kv_dtype="fp8") > 50


def test_pct():
    assert pct([1, 2, 3, 4, 5], 50) == 3 and pct([1, 2], 95) == pytest.approx(1.95)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_mock_server_and_bench():
    port = _free_port()
    srv = start_in_thread(create_app(FakeEngine(step_base_ms=2, step_per_seq_ms=0.1, max_num_seqs=4)), port)
    try:
        r1 = asyncio.run(run_level(f"http://127.0.0.1:{port}/v1", "mock", 1, 4, max_tokens=8))
        r4 = asyncio.run(run_level(f"http://127.0.0.1:{port}/v1", "mock", 4, 8, max_tokens=8))
    finally:
        srv.should_exit = True
    assert r1["errors"] == 0 and r4["errors"] == 0
    assert r1["mean_out_tokens"] == 8                                     # usage из stream_options
    assert r4["out_tok_per_s"] > r1["out_tok_per_s"] * 1.5               # батчинг даёт рост пропускной
    assert "TTFT" in format_table([r1, r4])


def test_hf_local_helpers():
    assert pick_device("cpu") == "cpu" and pick_device() in {"cuda", "mps", "cpu"}

    class S(BaseModel):
        floors: int

    msgs = HFLocalLLM._with_schema([{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}], S)
    assert msgs[0]["content"].startswith("sys") and '"floors"' in msgs[0]["content"] and len(msgs) == 2
