"""Тесты гл. 20: конфиги репозитория Triton, Python backend без сервера, шлюз FastAPI с подменённым клиентом,
разбор метрик. Без Docker и GPU."""
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from bimai.trt.triton_repo import REPO, REPO_GPU, SERVER_DIR, _LINE, check_repository, model_stats, parse_config


def test_no_top_level_triton_dir_shadows_package():
    # каталог BL/triton перекрыл бы пакет `triton`, который проверяет PyTorch → ломается import transformers
    assert not (SERVER_DIR.parent / "triton").exists()


def test_all_configs_parse_and_names_match():
    for repo in (REPO, REPO_GPU):
        for d in (p for p in repo.iterdir() if p.is_dir()):
            cfg = parse_config(d / "config.pbtxt")
            assert cfg.name == d.name
            assert (d / "1").is_dir(), f"{d.name}: нет версии 1/"


def test_repository_consistency():
    assert check_repository() == []
    assert check_repository(REPO_GPU, also=(REPO,)) == []                  # GPU-ансамбль видит токенизатор


def test_key_config_choices():
    rr = parse_config(REPO / "reranker_onnx" / "config.pbtxt")
    assert rr.backend == "onnxruntime" and rr.max_batch_size == 64
    assert rr.dynamic_batching.max_queue_delay_microseconds > 0 and list(rr.dynamic_batching.preferred_batch_size)
    assert rr.model_warmup[0].inputs["input_ids"].zero_data                 # не random_data: id вне словаря
    ens = parse_config(REPO / "rerank" / "config.pbtxt")
    assert [s.model_name for s in ens.ensemble_scheduling.step] == ["tokenizer_rerank", "reranker_onnx"]
    trt = parse_config(REPO_GPU / "reranker_trt" / "config.pbtxt")
    assert trt.platform == "tensorrt_plan" and trt.instance_group[0].kind == 1   # KIND_GPU


def test_check_repository_catches_broken_ensemble(tmp_path):
    repo = tmp_path / "repo"
    shutil.copytree(REPO, repo, ignore=shutil.ignore_patterns("*.onnx", "tokenizer.json"))
    p = repo / "rerank" / "config.pbtxt"
    p.write_text(p.read_text().replace('model_name: "reranker_onnx"', 'model_name: "reranker_onx"'))
    shutil.rmtree(repo / "e5_onnx" / "1")
    problems = check_repository(repo)
    assert any("reranker_onx" in x for x in problems) and any("e5_onnx: нет каталога версии" in x for x in problems)


TOKJSON = REPO / "tokenizer_rerank" / "1" / "tokenizer.json"


@pytest.mark.skipif(not TOKJSON.exists(), reason="репозиторий не подготовлен (python -m bimai.trt.triton_repo)")
def test_python_backend_tokenizer_matches_hf():
    from transformers import AutoTokenizer

    from bimai.trt.export import encode_pairs
    from bimai.trt.pb_mock import load_python_model, run_python_model

    m = load_python_model(REPO / "tokenizer_rerank")
    q, docs = "снеговая нагрузка", ["Вес снегового покрова 2.0 кПа", "длинный пункт " * 300]
    out1, out2 = run_python_model(m, {"QUERY": [q, q], "DOC": docs}, {"QUERY": [q], "DOC": ["x"]})
    ref = encode_pairs(AutoTokenizer.from_pretrained(str(TOKJSON.parent)), q, docs)
    assert (out1["input_ids"] == ref["input_ids"]).all() and (out1["attention_mask"] == ref["attention_mask"]).all()
    assert out1["input_ids"].shape[1] == 512 and out2["input_ids"].shape[0] == 1     # у каждого запроса своя длина


# ---------------------------------------------------------------- шлюз
_GW = {}


def _load_gateway():
    """Модуль шлюза загружаем один раз: метрики Prometheus регистрируются при импорте."""
    if "mod" not in _GW:
        spec = importlib.util.spec_from_file_location("gw_app", SERVER_DIR / "gateway" / "app.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["gw_app"] = mod                  # pydantic разрешает аннотации через sys.modules
        spec.loader.exec_module(mod)
        _GW["mod"] = mod
    return _GW["mod"]


class _Res:
    def __init__(self, arr):
        self.arr = arr

    def as_numpy(self, name):
        return self.arr


class FakeTriton:
    """Подмена tritonclient.http.aio.InferenceServerClient: оценка = длина пункта, эмбеддинг = единичный вектор."""

    def __init__(self, ready=True):
        self.ready, self.seen = ready, {}

    async def infer(self, model, inputs, outputs=None):
        data = {i.name(): i._np for i in inputs}
        self.seen[model] = data
        if model.startswith("rerank"):
            return _Res(np.array([[len(x[0])] for x in data["DOC"]], dtype=np.float32))
        v = np.zeros((len(data["TEXT"]), 384), np.float32)
        v[:, 0] = 1
        return _Res(v)

    async def is_server_live(self):
        return True

    async def is_server_ready(self):
        return self.ready

    async def is_model_ready(self, name):
        return self.ready

    async def close(self):
        pass


@pytest.fixture()
def gw(monkeypatch):
    mod = _load_gateway()
    orig = mod.tc.InferInput.set_data_from_numpy

    def keep(self, arr, *a, **k):                    # сохраняем массив, чтобы подмена его прочитала
        self._np = arr
        return orig(self, arr, *a, **k)

    monkeypatch.setattr(mod.tc.InferInput, "set_data_from_numpy", keep)
    fake = FakeTriton()
    monkeypatch.setattr(mod.tc, "InferenceServerClient", lambda url: fake)   # lifespan создаст подмену
    with TestClient(mod.app) as c:
        yield c, fake, mod


def test_gateway_rerank_sorts_and_limits(gw):
    c, fake, _ = gw
    r = c.post("/rerank", json={"query": "снег", "passages": ["a", "ccc", "bb"], "top_k": 2})
    assert r.status_code == 200
    assert [x["index"] for x in r.json()["results"]] == [1, 2]
    q = fake.seen["rerank"]["QUERY"]
    assert q.shape == (3, 1) and q[0, 0] == "снег".encode()                 # вопрос повторён для каждой пары
    assert c.post("/rerank", json={"query": "q", "passages": ["p"] * 65}).status_code == 422
    assert c.post("/rerank", json={"query": "", "passages": ["p"]}).status_code == 422


def test_gateway_embed_prefix_and_metrics(gw):
    c, fake, _ = gw
    r = c.post("/embed", json={"texts": ["высота этажа"], "kind": "passage"})
    assert r.status_code == 200 and r.json()["dim"] == 384
    assert fake.seen["embed_e5"]["TEXT"][0, 0].decode().startswith("passage: ")
    m = c.get("/metrics").text
    assert 'gateway_requests_total{route="/embed",status="200"}' in m and "gateway_triton_seconds_bucket" in m


def test_gateway_readiness(gw):
    c, fake, _ = gw
    assert c.get("/readyz").status_code == 200
    fake.ready = False
    assert c.get("/readyz").status_code == 503
    assert c.get("/healthz").json()["triton_live"] is True


# ---------------------------------------------------------------- метрики и конфиги стека
def test_metrics_parsing_and_model_stats():
    text = """# HELP nv_inference_request_success x
nv_inference_request_success{model="reranker_onnx",version="1"} 10
nv_inference_count{model="reranker_onnx",version="1"} 200
nv_inference_exec_count{model="reranker_onnx",version="1"} 5
nv_inference_queue_duration_us{model="reranker_onnx",version="1"} 3000
nv_inference_compute_infer_duration_us{model="reranker_onnx",version="1"} 1e6"""
    samples = []
    for line in text.splitlines():
        mm = _LINE.match(line)
        if mm:
            labels = dict(kv.split("=", 1) for kv in mm.group(2).split(","))
            samples.append((mm.group(1), {k: v.strip('"') for k, v in labels.items()}, float(mm.group(3))))
    s = model_stats(samples, "reranker_onnx")
    assert s["avg_batch"] == 40 and s["avg_queue_us"] == 300 and s["avg_compute_us"] == 1e5


def test_compose_and_prometheus_files():
    for f in ("compose.yaml", "compose.gpu.yaml", "prometheus/prometheus.yml"):
        yaml.safe_load((SERVER_DIR / f).read_text())
    prom = yaml.safe_load((SERVER_DIR / "prometheus/prometheus.yml").read_text())
    targets = {j["job_name"]: j["static_configs"][0]["targets"][0] for j in prom["scrape_configs"]}
    assert targets["triton"] == "triton:8002"
    comp = yaml.safe_load((SERVER_DIR / "compose.yaml").read_text())
    assert "8002:8002" in comp["services"]["triton"]["ports"]
    assert comp["services"]["gateway"]["depends_on"]["triton"]["condition"] == "service_healthy"
