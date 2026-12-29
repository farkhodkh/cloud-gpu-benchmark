"""Тесты гл. 22 (MLOps): дрейф, барьер, поведенческие тесты, выкатка, сервис (TestClient + ORT), конфиги CI/CD,
Prometheus, Grafana, Helm. Модельные тесты пропускаются, если нет артефактов гл. 19 (runs/ch19/...).
Интеграция с живым Triton — переменная TRITON_URL (иначе пропуск).

    python -m pytest -q tests/test_mlops.py
    TRITON_URL=http://127.0.0.1:8100 python -m pytest -q tests/test_mlops.py -k triton_live
"""
from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pytest
import yaml

from mlops import ROOT, load_params
from mlops.drift import (
    FEATURES,
    OnlineDrift,
    build_reference,
    categorical_psi,
    proportions,
    psi,
    psi_table,
    shift_traffic,
    text_features,
)

CH19 = ROOT / "runs" / "ch19"
ONNX = CH19 / "onnx" / "model.onnx"
CLF_DIR = CH19 / "intent-classifier"
needs_onnx = pytest.mark.skipif(not ONNX.exists(), reason="нет runs/ch19/onnx (лаба 19.5)")
needs_clf = pytest.mark.skipif(not (CLF_DIR / "metrics.json").exists(), reason="нет runs/ch19/intent-classifier (лаба 19.4)")


def _texts(split: str) -> list[dict]:
    rows = [json.loads(x) for x in (ROOT / "bimai/data/intents/intents.jsonl").read_text(encoding="utf-8").splitlines()]
    return [r for r in rows if r["split"] == split]


# ---------------------------------------------------------------- дрейф
def test_psi_zero_on_same_and_large_on_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    edges = np.quantile(a, np.linspace(0, 1, 11)[1:-1])
    assert psi(proportions(a, edges), proportions(rng.normal(0, 1, 5000), edges)) < 0.02
    assert psi(proportions(a, edges), proportions(rng.normal(1.5, 1, 5000), edges)) > 0.25


def test_text_drift_detects_long_and_translit_traffic():
    train = [r["text"] for r in _texts("train")]
    test = [r["text"] for r in _texts("test")]
    ref = text_features(train)
    same = psi_table(ref, text_features(test))
    long = psi_table(ref, text_features(shift_traffic(test, "long")))
    lat = psi_table(ref, text_features(shift_traffic(test, "translit")))
    assert set(same) == set(FEATURES)
    assert long["n_chars"] > 0.25 > same["n_chars"]
    assert lat["latin_ratio"] > 1.0


def test_online_drift_window_and_reference():
    train = [r["text"] for r in _texts("train")]
    ref = build_reference(train)
    d = OnlineDrift(ref, window=100, min_n=50)
    assert all(np.isnan(v) for v in d.psi().values())          # окно не набрано
    for t in train[:100]:
        d.add(t)
    calm = d.psi()
    for t in shift_traffic(train[:100], "long"):
        d.add(t)
    assert d.psi()["n_chars"] > 0.25 > calm["n_chars"]


def test_categorical_psi():
    cls = ["a", "b"]
    assert categorical_psi(["a", "b"] * 50, ["a", "b"] * 50, cls) == 0
    assert categorical_psi(["a", "b"] * 50, ["a"] * 90 + ["b"] * 10, cls) > 0.25


# ---------------------------------------------------------------- барьер
EVAL_OK = {"test": {"macro_f1": 0.92, "hand_accuracy": 0.91, "min_class_f1": 0.82, "ece": 0.05},
           "behavior": {"pass_rate": 0.97}}


def test_gate_passes_and_fails():
    from mlops.gate import check_model

    g = load_params()["gate"]
    assert all(r.ok for r in check_model(EVAL_OK, {"parity_ok": True}, g, champion_f1=0.9174))
    bad_ece = json.loads(json.dumps(EVAL_OK))
    bad_ece["test"]["ece"] = 0.16
    res = check_model(bad_ece, {"parity_ok": True}, g)
    assert [r.metric for r in res if not r.ok] == ["clf.ece"]
    worse = check_model(EVAL_OK, {"parity_ok": True}, g, champion_f1=0.95)    # хуже чемпиона на 3 пункта
    assert [r.metric for r in worse if not r.ok] == ["clf.macro_f1_vs_champion"]
    assert not all(r.ok for r in check_model(EVAL_OK, {"parity_ok": False}, g))


def test_params_have_all_sections_used_by_dvc():
    p = load_params()
    dvc = yaml.safe_load((ROOT / "dvc.yaml").read_text())
    for st in dvc["stages"].values():
        for key in st.get("params", []):
            sec, *rest = key.split(".")
            assert sec in p and (not rest or rest[0] in p[sec]), key
        mod = st["cmd"].split()[-1]
        assert (ROOT / (mod.replace(".", "/") + ".py")).exists(), mod
    assert p["gate"]["min_macro_f1"] == 0.90              # регрессионный порог из гл. 19


# ---------------------------------------------------------------- поведенческие тесты
class RuleClf:
    labels = ["norms_question", "design_request", "load_calculation", "estimate_request", "documentation_request",
              "out_of_scope"]
    keys = [("норм", 0), ("проект", 1), ("нагрузк", 2), ("стоим", 3), ("смет", 3), ("раздел", 4)]

    def logits(self, texts):
        out = np.zeros((len(texts), 6))
        for i, t in enumerate(texts):
            hit = [j for k, j in self.keys if k in t.lower()]
            out[i, hit[-1] if hit else 5] = 5.0
        return out


def test_behavior_runner_structure():
    from mlops.behavior import format_behavior, run_behavior

    rep = run_behavior(RuleClf())
    assert {"MFT", "DIR"} <= set(rep["suites"]) and any(k.startswith("INV.") for k in rep["suites"])
    assert 0 < rep["pass_rate"] < 1 and rep["n"] > 100
    assert "ИТОГО" in format_behavior(rep)


@needs_onnx
def test_behavior_ch19_model():
    from bimai.hf.infer import IntentClassifierORT
    from mlops.behavior import run_behavior

    rep = run_behavior(IntentClassifierORT(ONNX))
    assert rep["suites"]["MFT"]["pass_rate"] == 1.0
    assert rep["pass_rate"] >= load_params()["gate"]["min_behavior_pass"]


@needs_clf
def test_classifier_regression_threshold():
    m = json.loads((CLF_DIR / "metrics.json").read_text())["metrics"]
    assert m["test_macro_f1"] >= 0.90


# ---------------------------------------------------------------- выкатка и сервис
@pytest.fixture(scope="module")
def bundle_dir(tmp_path_factory):
    if not ONNX.exists():
        pytest.skip("нет runs/ch19/onnx")
    d = tmp_path_factory.mktemp("bundle")
    for f in ("model.onnx", "tokenizer.json", "tokenizer_config.json", "config.json"):
        os.link(CH19 / "onnx" / f, d / f) if f == "model.onnx" else shutil.copy2(CH19 / "onnx" / f, d / f)
    from bimai.hf.infer import load_labels
    (d / "serving.json").write_text(json.dumps({"max_length": 64, "labels": load_labels(d), "output": "logits"}))
    (d / "drift_reference.json").write_text(json.dumps(build_reference([r["text"] for r in _texts("train")])))
    return d


def test_triton_config_template_parses(tmp_path):
    from bimai.trt.triton_repo import parse_config
    from mlops.deploy import write_config

    p = write_config(tmp_path, ["2", "1"])
    cfg = parse_config(p)
    assert cfg.name == "intent_classifier" and list(cfg.version_policy.specific.versions) == [1, 2]
    assert cfg.max_batch_size == 64 and [i.name for i in cfg.input] == ["input_ids", "attention_mask"]


def test_deploy_files_and_atomic_routing(tmp_path, bundle_dir):
    from mlops.deploy import deploy

    r = deploy(tmp_path, None, versions={"1": bundle_dir, "2": bundle_dir}, stable="1", canary="2",
               canary_weight=0.25, with_onnx_in_bundle=True, log=lambda *_: None)
    assert r["canary"] == "2" and r["canary_weight"] == 0.25
    assert (tmp_path / "triton_repo/intent_classifier/2/model.onnx").exists()
    assert (tmp_path / "bundles/1/serving.json").exists() and not (tmp_path / "routing.json.tmp").exists()
    r = deploy(tmp_path, None, versions={"1": bundle_dir}, stable="1", log=lambda *_: None)   # откат канарейки
    assert r["canary"] is None and r["canary_weight"] == 0.0


@pytest.fixture()
def client(tmp_path, bundle_dir):
    from fastapi.testclient import TestClient

    from mlops.deploy import deploy
    from mlops.service.app import create_app

    deploy(tmp_path, None, versions={"1": bundle_dir, "2": bundle_dir}, stable="1", with_onnx_in_bundle=True,
           log=lambda *_: None)
    return TestClient(create_app(tmp_path, "ort")), tmp_path


def test_service_classify_feedback_metrics(client):
    c, _ = client
    r = c.post("/classify", json={"text": "Что входит в раздел АР?"}).json()
    assert r["intent"] == "documentation_request" and r["model_version"] == "1" and r["route"] == "stable"
    assert c.post("/feedback", json={"request_id": r["request_id"], "true_intent": "documentation_request"}).json()["outcome"] == "correct"
    assert c.post("/feedback", json={"request_id": "nope", "true_intent": "out_of_scope"}).status_code == 404
    assert c.post("/feedback", json={"request_id": r["request_id"], "true_intent": "weather"}).status_code == 422
    assert c.post("/classify", json={"text": ""}).status_code == 422
    m = c.get("/metrics").text
    assert 'intent_feedback_total{model_version="1",outcome="correct"} 1.0' in m
    assert 'intent_routing_weight{model_version="1"} 1.0' in m


def test_service_routing_reload_without_restart(client):
    from mlops.deploy import write_routing

    c, serving = client
    write_routing(serving, "1", "2", 1.0)          # вся доля на канарейку
    assert c.post("/classify", json={"text": "Посоветуй рецепт борща"}).json()["route"] == "canary"
    write_routing(serving, "2")                    # «промоушен»: stable = 2
    r = c.post("/classify", json={"text": "Посоветуй рецепт борща"}).json()
    assert (r["model_version"], r["route"]) == ("2", "stable")


def test_service_drift_gauge(client):
    c, _ = client
    texts = shift_traffic([r["text"] for r in _texts("test")][:120], "long")
    for t in texts:
        c.post("/classify", json={"text": t})
    line = next(x for x in c.get("/metrics").text.splitlines() if x.startswith('intent_input_drift_psi{feature="n_chars"}'))
    assert float(line.split()[-1]) > 0.25


@needs_onnx
def test_tokenizers_parity_with_transformers(bundle_dir):
    """Сервис и pyfunc токенизируют библиотекой tokenizers, гл. 19 — AutoTokenizer: id должны совпадать."""
    from transformers import AutoTokenizer

    from mlops.service.app import Bundle

    b = Bundle(bundle_dir)
    hf = AutoTokenizer.from_pretrained(str(bundle_dir))
    texts = [r["text"] for r in _texts("test")][:50] + ["очень " * 80 + "длинный запрос"]
    ids, mask = b.encode(texts)
    ref = hf(texts, padding=True, truncation=True, max_length=64, return_tensors="np")
    assert np.array_equal(ids, ref["input_ids"]) and np.array_equal(mask, ref["attention_mask"])


@pytest.mark.skipif(not os.environ.get("TRITON_URL"), reason="нужен запущенный стек: TRITON_URL")
def test_triton_live_versions():
    import httpx

    url = os.environ["TRITON_URL"]
    idx = httpx.post(f"{url}/v2/repository/index", json={}, timeout=5).json()
    ready = [m for m in idx if m["name"] == "intent_classifier" and m.get("state") == "READY"]
    assert ready, idx


# ---------------------------------------------------------------- CI/CD, мониторинг, Helm
WF = ROOT / ".github" / "workflows"


def test_workflows_structure():
    for name in ("ci.yml", "model.yml", "release.yml"):
        wf = yaml.safe_load((WF / name).read_text())
        assert wf["permissions"]["contents"] == "read", name          # минимум прав по умолчанию
        assert wf["jobs"], name
        text = (WF / name).read_text()
        assert "secrets." not in text or "${{ secrets." in text
        assert "@main" not in text and "@master" not in text, f"{name}: действия закрепляются версией"
    rel = yaml.safe_load((WF / "release.yml").read_text())
    assert rel["jobs"]["deploy-production"]["environment"] == "production"
    assert rel["jobs"]["build"]["permissions"]["packages"] == "write"


def test_prometheus_rules_and_helm_copy_in_sync():
    rules = ROOT / "mlops/stack/prometheus/rules.yml"
    assert rules.read_text() == (ROOT / "helm/normabim/files/rules.yml").read_text(), "скопируйте rules.yml в чарт"
    groups = yaml.safe_load(rules.read_text())["groups"]
    alerts = {r["alert"] for g in groups for r in g["rules"] if "alert" in r}
    assert {"IntentOnlineAccuracyLow", "IntentInputDriftHigh", "IntentServiceDown", "GPUMemoryAlmostFull"} <= alerts
    for g in groups:
        for r in g["rules"]:
            assert r["expr"].strip() and ("alert" not in r or r["labels"]["severity"] in ("critical", "warning", "info"))


def test_grafana_dashboard_and_alertmanager():
    d = json.loads((ROOT / "mlops/stack/grafana/dashboards/normabim-mlops.json").read_text())
    assert d["uid"] == "normabim-mlops" and len(d["panels"]) >= 10
    assert all(t["expr"] for p in d["panels"] for t in p["targets"])
    am = yaml.safe_load((ROOT / "mlops/stack/alertmanager/alertmanager.yml").read_text())
    names = {r["name"] for r in am["receivers"]}
    assert am["route"]["receiver"] in names and all(r["receiver"] in names for r in am["route"]["routes"])


def test_compose_no_plaintext_secrets():
    c = yaml.safe_load((ROOT / "mlops/stack/compose.yaml").read_text())
    pw = c["services"]["grafana"]["environment"]["GF_SECURITY_ADMIN_PASSWORD"]
    assert pw.startswith("${") , "пароль Grafana — только из окружения"


@pytest.mark.skipif(not shutil.which("helm"), reason="helm не установлен")
def test_helm_template_cpu_and_gpu():
    import subprocess

    for v, gpu in (("values-cpu.yaml", False), ("values-gpu.yaml", True)):
        out = subprocess.run(["helm", "template", "t", str(ROOT / "helm/normabim"), "-f", str(ROOT / "helm/normabim" / v)],
                             capture_output=True, text=True, check=True).stdout
        docs = [x for x in yaml.safe_load_all(out) if x]
        kinds = {x["kind"] for x in docs}
        deps = {x["metadata"]["name"]: x for x in docs if x["kind"] == "Deployment"}
        assert ("t-vllm" in deps) == gpu and ("PrometheusRule" in kinds) == gpu
        tri = deps["t-triton"]["spec"]["template"]["spec"]["containers"][0]
        assert ("nvidia.com/gpu" in tri["resources"].get("limits", {})) == gpu
