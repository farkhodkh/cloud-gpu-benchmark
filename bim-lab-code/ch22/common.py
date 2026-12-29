"""Общие помощники лаб гл. 22: учебный git-репозиторий, запуск команд с выводом, ожидание HTTP."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

BL = Path(__file__).resolve().parents[1]
RUNS = BL / "runs" / "ch22"
REPO = RUNS / "repo"                 # учебный ML-репозиторий (git + DVC), «как будто git clone» bim-lab-code
REMOTE = RUNS / "dvc-remote"         # локальное хранилище DVC (вместо S3/MinIO)
VENV_BIN = Path(sys.executable).parent
# что входит в ML-репозиторий классификатора: пакет, обвязка MLOps, конвейер, CI, IaC (без runs/ и тяжёлого)
REPO_ITEMS = ("bimai", "mlops", "dvc.yaml", "params.yaml", "MLproject", "python_env.yaml", ".github", "helm", "terraform", "requirements",
              "tests/test_mlops.py")
GITIGNORE = """# артефакты и кэши — не в git (модели и данные версионирует DVC)
runs/
__pycache__/
.pytest_cache/
.venv/
*.env
.env*
mlflow.db
"""


sys.stdout.reconfigure(line_buffering=True)   # вывод лабы в лог — в правильном порядке


def env(**extra: str) -> dict:
    e = os.environ.copy()
    e["PATH"] = f"{VENV_BIN}{os.pathsep}{e['PATH']}"   # python/dvc/mlflow из venv курса
    e.update({"HF_HUB_OFFLINE": "1", "DVC_NO_ANALYTICS": "1", "MLFLOW_DISABLE_AGENT_HINT": "1",
              "TOKENIZERS_PARALLELISM": "false", "PYTHONWARNINGS": "ignore", "GIT_TERMINAL_PROMPT": "0",
              "MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR": "false"})
    e.update(extra)
    return e


def sh(cmd: str, cwd: Path = REPO, check: bool = True, show: bool = True, tail: int | None = 40,
       grep: tuple[str, ...] = (), extra_env: dict | None = None) -> subprocess.CompletedProcess:
    """Выполнить команду оболочки, напечатать её и (хвост) вывода — так, как увидит студент в терминале."""
    if show:
        print(f"$ {cmd}")
    t0 = time.perf_counter()
    r = subprocess.run(cmd, shell=True, cwd=cwd, env=env(**(extra_env or {})), capture_output=True, text=True)
    out = (r.stdout + r.stderr).rstrip()
    lines = [x for x in out.splitlines() if not grep or any(g in x for g in grep)]
    lines = [x for x in lines if "_pytree.py" not in x and "Redirects are currently" not in x]
    if show and lines:
        cut = lines[-tail:] if tail else lines
        if tail and len(lines) > tail:
            print(f"  … ({len(lines) - tail} строк выше)")
        print("\n".join("  " + x for x in cut))
    if show:
        print(f"  [код {r.returncode}, {time.perf_counter() - t0:.1f} с]")
    if check and r.returncode != 0:
        raise SystemExit(f"команда упала: {cmd}\n{out[-3000:]}")
    return r


def build_repo(dst: Path = REPO, fresh: bool = True) -> Path:
    """Собрать учебный репозиторий из bim-lab-code: копия нужных файлов + git init + первый коммит."""
    if fresh and dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    ign = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")
    for item in REPO_ITEMS:
        src = BL / item
        if not src.exists():
            continue
        (dst / item).parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst / item, ignore=ign)
        else:
            shutil.copy2(src, dst / item)
    (dst / ".gitignore").write_text(GITIGNORE, encoding="utf-8")
    sh("git init -q -b main && git config user.name 'NormaBIM Lab' && git config user.email lab@example.invalid "
       "&& git config commit.gpgsign false", dst, show=False)
    return dst


def wait_http(url: str, timeout: float = 120, ok=(200,)) -> float:
    import httpx

    t0 = time.time()
    while True:
        try:
            if httpx.get(url, timeout=3).status_code in ok:
                return time.time() - t0
        except httpx.HTTPError:
            pass
        if time.time() - t0 > timeout:
            raise TimeoutError(url)
        time.sleep(1)


# ---------------------------------------------------------------- MLflow tracking server (локальный)
MLFLOW_PORT = 5055
MLFLOW_URI = f"http://127.0.0.1:{MLFLOW_PORT}"
MLFLOW_DIR = RUNS / "mlflow"


def start_mlflow() -> subprocess.Popen | None:
    """sqlite — хранилище метаданных (эксперименты, запуски, реестр), каталог — артефакты (модели, файлы).
    --serve-artifacts: клиенты получают артефакты через сервер (mlflow-artifacts:/), им не нужен доступ к диску.
    Если сервер уже запущен (другая лаба) — используем его."""
    import httpx

    try:
        if httpx.get(f"{MLFLOW_URI}/health", timeout=2).status_code == 200:
            print(f"MLflow уже запущен: {MLFLOW_URI}")
            return None
    except httpx.HTTPError:
        pass
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [str(VENV_BIN / "mlflow"), "server", "--backend-store-uri", f"sqlite:///{MLFLOW_DIR / 'mlflow.db'}",
           "--artifacts-destination", str(MLFLOW_DIR / "artifacts"), "--serve-artifacts",
           "--host", "127.0.0.1", "--port", str(MLFLOW_PORT), "--workers", "1"]
    print("$ " + " ".join(c if " " not in c else repr(c) for c in cmd).replace(str(BL) + "/", ""))
    log = open(MLFLOW_DIR / "server.log", "a")
    p = subprocess.Popen(cmd, cwd=BL, env=env(), stdout=log, stderr=subprocess.STDOUT)
    t = wait_http(f"{MLFLOW_URI}/health", timeout=120)
    print(f"  MLflow готов за {t:.1f} с: {MLFLOW_URI} (UI в браузере)")
    return p


def stop_mlflow(p: subprocess.Popen | None) -> None:
    if p is not None:
        p.terminate()
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()
        print("MLflow остановлен")
