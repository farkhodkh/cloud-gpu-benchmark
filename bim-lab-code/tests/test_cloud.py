"""Тесты cloud/: preflight на подставном nvidia-smi, калькулятор стоимости, idle_shutdown в DRY_RUN.
Без GPU, без сети, без аккаунтов у провайдеров."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cloud"))

import cost_calc as cc  # noqa: E402
import gpu_preflight as gp  # noqa: E402

SMI_4090 = "0, NVIDIA GeForce RTX 4090, 8.9, 620.18, 24564, 0\n"
SMI_HEADER = "| NVIDIA-SMI 620.18      Driver Version: 620.18      CUDA Version: 13.5     |\n"
SMI_2GPU = ("0, NVIDIA L4, 8.9, 590.44, 23034, 3\n"
            "1, NVIDIA A100-SXM4-80GB, 8.0, 590.44, 81920, 97\n")
RUNTIMES = '{"io.containerd.runc.v2":{},"nvidia":{"path":"nvidia-container-runtime"},"runc":{}}'


def fake_runner(smi_query: str = SMI_4090, header: str = SMI_HEADER, runtimes: str = RUNTIMES,
                docker: str | None = "29.10.2"):
    def run(cmd):
        if cmd[0] == "nvidia-smi":
            return smi_query if any(a.startswith("--query-gpu") for a in cmd) else header
        if cmd[:2] == ["docker", "version"]:
            return docker
        if cmd[:2] == ["docker", "info"]:
            return runtimes if docker else None
        if cmd[0] == "nvidia-ctk":
            return "NVIDIA Container Toolkit CLI version 1.20.3\n"
        return None
    return run


def facts(**kw) -> gp.Facts:
    f = gp.collect(fake_runner(**kw), with_torch=False)
    f.torch, f.torch_cuda_build, f.torch_cuda_available = "2.16.0+cu135", "13.5", True
    return f


def statuses(checks, name):
    return [c.status for c in checks if c.name == name]


# ------------------------------------------------------------------ gpu_preflight: разбор


def test_parse_smi_query_and_header():
    gpus = gp.parse_smi_query(SMI_2GPU)
    assert [g.name for g in gpus] == ["NVIDIA L4", "NVIDIA A100-SXM4-80GB"]
    assert gpus[1].compute_cap == "8.0" and gpus[1].vram_mib == 81920 and gpus[1].util_pct == 97
    assert gp.parse_smi_query("") == [] and gp.parse_smi_query("No devices were found") == []
    assert gp.parse_smi_cuda(SMI_HEADER) == "13.5"
    assert gp.parse_smi_cuda("garbage") is None


def test_parse_docker_runtimes():
    assert gp.parse_docker_runtimes(RUNTIMES) == ["io.containerd.runc.v2", "nvidia", "runc"]
    assert gp.parse_docker_runtimes("not json") == []


def test_precision_by_cc():
    assert gp.precision((8, 0)) == ["fp16", "bf16"]
    assert gp.precision((8, 9)) == ["fp16", "bf16", "fp8"]
    assert gp.precision((12, 0)) == ["fp16", "bf16", "fp8", "nvfp4"]


# ------------------------------------------------------------------ gpu_preflight: профили


def test_rtx4090_passes_pytorch_vllm_triton():
    f = facts()
    for prof in ("pytorch", "vllm", "triton"):
        cs = gp.evaluate(f, gp.PROFILES[prof])
        assert gp.verdict(cs, True) == 0, [c for c in cs if c.status == gp.FAIL]
    assert statuses(gp.evaluate(f, gp.PROFILES["vllm"]), "драйвер") == ["PASS"]


def test_no_gpu_is_exit_2_with_clear_message():
    f = gp.collect(fake_runner(smi_query="", docker=None), with_torch=False)
    cs = gp.evaluate(f, gp.PROFILES["pytorch"])
    assert gp.verdict(cs, bool(f.gpus)) == 2
    assert any("нет NVIDIA GPU" in c.detail for c in cs)


def test_old_driver_fails_and_mid_driver_warns():
    old = facts(smi_query="0, NVIDIA GeForce RTX 4090, 8.9, 575.57, 24564, 0\n")
    assert statuses(gp.evaluate(old, gp.PROFILES["pytorch"]), "драйвер") == ["FAIL"]
    mid = facts(smi_query="0, NVIDIA GeForce RTX 4090, 8.9, 590.44, 24564, 0\n")
    cs = gp.evaluate(mid, gp.PROFILES["pytorch"])
    assert statuses(cs, "драйвер") == ["WARN"] and gp.verdict(cs, True) == 0


def test_compute_capability_and_vram_limits():
    t4 = facts(smi_query="0, Tesla T4, 7.5, 620.18, 15360, 0\n")
    q = gp.evaluate(t4, gp.PROFILES["qlora"])               # bf16 нужен CC 8.0, а у T4 7.5
    assert statuses(q, "compute capability") == ["FAIL"]
    assert statuses(q, "VRAM") == ["PASS"]                  # 15 GiB >= 14: памяти хватает, не хватает CC
    small = facts(smi_query="0, NVIDIA A2, 8.6, 620.18, 15000, 0\n")
    assert statuses(gp.evaluate(small, gp.PROFILES["vllm"]), "VRAM") == ["FAIL"]   # 14.6 GiB < 22
    l4 = facts(smi_query="0, NVIDIA L4, 8.9, 620.18, 23034, 0\n")                  # L4 «24 GB» = 22.5 GiB
    assert statuses(gp.evaluate(l4, gp.PROFILES["vllm"]), "VRAM") == ["PASS"]
    assert statuses(gp.evaluate(t4, gp.PROFILES["triton"]), "compute capability") == ["PASS"]


def test_best_gpu_selected_and_busy_warning_and_fp8_note():
    f = facts(smi_query=SMI_2GPU)
    cs = gp.evaluate(f, gp.PROFILES["vllm"])                # лучшая — A100 80 GB (CC 8.0, загрузка 97 %)
    assert statuses(cs, "VRAM") == ["PASS"]
    assert statuses(cs, "загрузка GPU") == ["WARN"]
    assert statuses(cs, "FP8") == ["WARN"]


def test_docker_without_nvidia_runtime_fails_on_gpu_host():
    f = facts(runtimes='{"runc":{}}')
    cs = gp.evaluate(f, gp.PROFILES["triton"])
    assert statuses(cs, "Docker + NVIDIA runtime") == ["FAIL"]
    assert statuses(gp.evaluate(f, gp.PROFILES["pytorch"]), "Docker") == ["INFO"]   # PyTorch Docker не нужен


def test_torch_cuda_major_newer_than_driver_fails():
    f = facts(header="CUDA Version: 12.8")
    f.gpus[0].driver = "570.124"
    cs = gp.evaluate(f, gp.PROFILES["pytorch"])
    assert statuses(cs, "torch ↔ драйвер") == ["FAIL"]
    f2 = facts(header="CUDA Version: 13.2")                 # та же major-версия → minor compatibility
    assert statuses(gp.evaluate(f2, gp.PROFILES["pytorch"]), "torch ↔ драйвер") == ["WARN"]


def test_main_runs_on_this_machine(capsys):
    code = gp.main(["--profile", "all"])
    out = capsys.readouterr().out
    assert code in (0, 1, 2)
    assert "Профиль qlora" in out
    if code == 2:
        assert "нет NVIDIA GPU" in out


# ------------------------------------------------------------------ cost_calc


@pytest.fixture(scope="module")
def prices():
    return cc.load_yaml(ROOT / "cloud" / "prices.yaml")


@pytest.fixture(scope="module")
def labs():
    return cc.load_yaml(ROOT / "cloud" / "labs.yaml")["labs"]


def test_prices_have_date_sources_and_explicit_nulls(prices):
    assert prices["meta"]["date"] == "2026-12-22"
    for key, prov in prices["providers"].items():
        assert prov["source"].startswith("https://"), key
        assert set(prov["gpus"]) == set(prices["gpu_classes"]), key   # каждая ячейка явно: цена или null
        for g, e in prov["gpus"].items():
            assert "price" in e and (e["price"] is None or 0 < e["price"] < 20), (key, g)


def test_quote_math_and_null_price(prices):
    q = cc.quote(prices, "runpod", "RTX4090", 3, volume_gb=0)
    assert q.total == round(3 * prices["providers"]["runpod"]["gpus"]["RTX4090"]["price"], 2)
    with_vol = cc.quote(prices, "runpod", "RTX4090", 730, volume_gb=100)    # месяц тома 100 ГБ
    assert with_vol.storage_cost == round(100 * prices["providers"]["runpod"]["storage_gb_month"], 2)
    assert cc.quote(prices, "lambda", "RTX4090", 3).total is None             # нет данных ≠ 0
    with pytest.raises(KeyError):
        cc.price(prices, "runpod", "RTX9999")


def test_cheapest_skips_missing(prices):
    qs = [cc.quote(prices, p, "RTX4090", 2) for p in prices["providers"]]
    best = cc.cheapest(qs)
    assert best is not None and best.total == min(q.total for q in qs if q.total is not None)
    assert cc.cheapest([cc.quote(prices, "lambda", "L4", 1)]) is None


def test_needs_vm_skips_pod_providers(prices, labs):
    lab = next(x for x in labs if x["id"] == "14.2-gpu")
    qs = {q.provider: q for q in cc.lab_quotes(prices, lab)}
    assert qs["runpod"].total is None and "VM" in qs["runpod"].variant
    assert qs["nebius"].total is not None
    plain = next(x for x in labs if x["id"] == "10.3")
    assert {q.provider: q for q in cc.lab_quotes(prices, plain)}["runpod"].total is not None


def test_labs_file_is_consistent(prices, labs):
    ids = [x["id"] for x in labs]
    assert len(ids) == len(set(ids))
    for x in labs:
        assert x["gpu_min"] in prices["gpu_classes"] and x["gpu_rec"] in prices["gpu_classes"], x["id"]
        assert prices["gpu_classes"][x["gpu_rec"]]["vram_gib"] >= x["vram_min_gib"], x["id"]
        assert x["hours"] > 0 and x["status"] in ("ready", "placeholder")
    assert {"10.3", "11.4"} <= set(ids)
    # у каждой новой главы 18–22 есть хотя бы одна GPU-лаба: заглушка (placeholder) или готовая (ready)
    assert {x["chapter"] for x in labs} >= {18, 19, 20, 21, 22}


def test_cost_table_and_cli(prices, labs, capsys):
    table = cc.table_labs(prices, labs)
    assert all(x["id"] in table for x in labs) and "итого обязательные лабы" in table
    assert cc.main(["--lab", "10.3"]) == 0
    assert "Лаба 10.3" in capsys.readouterr().out
    assert cc.main(["--exclude", "vastai", "--gpu", "L40S", "--hours", "2"]) == 0
    out = capsys.readouterr().out
    assert "Runpod" in out and "Vast.ai" not in out
    assert cc.main(["--lab", "99.9"]) == 1


# ------------------------------------------------------------------ idle_shutdown.sh (DRY_RUN, подставной nvidia-smi)


@pytest.mark.skipif(shutil.which("bash") is None, reason="нужен bash")
@pytest.mark.parametrize("util,expect_stop", [("0", True), ("85", False)])
def test_idle_shutdown_dry_run(tmp_path, util, expect_stop):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "nvidia-smi").write_text(
        "#!/bin/sh\ncase \"$*\" in *query-compute-apps*) exit 0;; esac\necho " + util + "\n")
    (bin_dir / "ss").write_text("#!/bin/sh\nexit 0\n")      # нет SSH-сессий
    for p in bin_dir.iterdir():
        p.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "PROVIDER": "vastai", "IDLE_MINUTES": "0",
           "ONCE": "1", "DRY_RUN": "1", "CONTAINER_ID": "123", "CONTAINER_API_KEY": "secret-key-xyz"}
    r = subprocess.run(["bash", str(ROOT / "cloud" / "idle_shutdown.sh")], env=env,
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    assert f"gpu_util={util}%" in r.stdout
    assert ("vastai stop instance 123" in r.stdout) == expect_stop
    assert "secret-key-xyz" not in r.stdout                  # ключ не попадает в лог
