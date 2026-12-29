"""Тесты bimai.embed: метрики поиска, кэш эмбеддингов, протокол Embedder, E5 (если модель есть локально)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.embed import PRESETS, CachedEmbedder, E5Embedder, load_golden, ranking_metrics  # noqa: E402
from bimai.interfaces import Embedder  # noqa: E402

A, B, C, D = ("X", "1"), ("X", "2"), ("X", "3"), ("X", "4")


def test_metrics_single_keys():
    m = ranking_metrics([[A, B, C], [C, B, A]], [[A], [A, B]], ks=(1, 2))
    assert m["recall@1"] == pytest.approx((1 + 0) / 2)
    assert m["recall@2"] == pytest.approx((1 + 0.5) / 2)
    assert m["hit@2"] == pytest.approx(1.0)
    assert m["mrr"] == pytest.approx((1 + 1 / 2) / 2)
    assert m["ndcg@1"] == pytest.approx(0.5)


def test_metrics_chunks_and_dedup():
    # фрагмент из двух пунктов в топ-1 покрывает оба эталона; повтор того же фрагмента не считается
    m = ranking_metrics([[[A, B], [A, B], [C]]], [[A, B]], ks=(1, 2))
    assert m["recall@1"] == 1.0 and m["ndcg@1"] == pytest.approx(1.0)
    assert m["ndcg@2"] == pytest.approx(1 / (1 + 1 / np.log2(3)))     # вторая позиция ничего нового не добавила


def test_golden_loaded():
    g = load_golden()
    assert len(g) == 80 and all(q["gold"] for q in g)


class _Fake:
    model_name = "fake/model"
    dim = 3
    prefixes = {"query": "q: ", "passage": "p: "}
    calls = 0

    def encode(self, texts, kind):
        _Fake.calls += 1
        v = np.array([[len(t), 1.0, 0.0] for t in texts], dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_cached_embedder(tmp_path):
    emb = CachedEmbedder(_Fake(), tmp_path)
    assert isinstance(emb, Embedder)
    a = emb.encode(["раз", "два"], "passage")
    b = emb.encode(["раз", "два"], "passage")
    assert np.array_equal(a, b) and emb.hits == 1 and emb.misses == 1
    emb.encode(["раз", "три"], "passage")                 # другой текст — другой ключ
    assert emb.misses == 2 and len(list(tmp_path.glob("*.npy"))) == 2
    emb.encode(["вопрос"], "query")                       # запросы по умолчанию не кэшируются
    assert len(list(tmp_path.glob("*.npy"))) == 2


def test_presets_have_prefixes():
    assert PRESETS["e5-small"].query_prefix == "query: " and PRESETS["e5-small"].passage_prefix == "passage: "
    assert PRESETS["qwen3-emb-0.6b"].query_prefix.startswith("Instruct: ")


def _e5_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache("intfloat/multilingual-e5-small", "config.json"), str)
    except Exception:
        return False


@pytest.mark.skipif(not _e5_cached(), reason="модель intfloat/multilingual-e5-small не скачана")
def test_e5_embedder_real():
    emb = E5Embedder()
    assert isinstance(emb, Embedder) and emb.dim == 384
    q = emb.encode(["Какой вес снегового покрова в IV районе?"], kind="query")
    p = emb.encode(["Вес снегового покрова Sg по снеговым районам: IV — 2.0 кПа.",
                    "Минимальная площадь двухкомнатной квартиры 44 м²."], kind="passage")
    assert q.shape == (1, 384) and q.dtype == np.float32
    assert np.allclose(np.linalg.norm(p, axis=1), 1, atol=1e-4)
    s = (q @ p.T)[0]
    assert s[0] > s[1]
