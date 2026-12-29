"""Выкатка и откат классификатора: алиасы MLflow → репозиторий Triton → маршрутизация сервиса.

    export MLFLOW_TRACKING_URI=http://127.0.0.1:5055
    python -m mlops.deploy                                 # stable = @champion
    python -m mlops.deploy --canary-weight 0.1             # + canary = @challenger на 10 % трафика
    python -m mlops.deploy --status                        # что сейчас обслуживается

Откат — это НЕ «пересобрать старое»: перевесить алиас на прошлую версию и повторить deploy.
    python -m mlops.tracking alias --version 1 --alias champion && python -m mlops.deploy

Что делает deploy (идемпотентно — повторный запуск с теми же алиасами ничего не меняет):
    1. по алиасам находит версии в реестре и скачивает их ONNX-пакеты (если ещё не скачаны);
    2. кладёт model.onnx в triton_repo/intent_classifier/<версия>/, пакет токенизатора — в bundles/<версия>/;
    3. пишет config.pbtxt с version_policy { specific { versions: [...] } } и просит Triton перезагрузить модель
       (режим --model-control-mode=explicit) — версии вне списка Triton выгружает сам;
    4. ждёт готовности каждой версии и только потом атомарно переписывает routing.json для сервиса.
Порядок 3 → 4 важен: сервис не должен получить маршрут на версию, которую Triton ещё не загрузил.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

from mlops import MODEL_NAME, RUNS, TRITON_MODEL

TEMPLATE = Path(__file__).parent / "stack" / "triton" / "config.pbtxt.tmpl"
BUNDLE_FILES = ("tokenizer.json", "tokenizer_config.json", "serving.json", "drift_reference.json", "config.json")
DEFAULT_SERVING = RUNS / "serving"


def materialize(version: str, bundle_dir: Path, serving: Path, with_onnx_in_bundle: bool = False) -> None:
    mdir = serving / "triton_repo" / TRITON_MODEL / version
    mdir.mkdir(parents=True, exist_ok=True)
    if not (mdir / "model.onnx").exists():
        shutil.copy2(bundle_dir / "model.onnx", mdir / "model.onnx")
    bdir = serving / "bundles" / version
    bdir.mkdir(parents=True, exist_ok=True)
    for f in BUNDLE_FILES:
        if (bundle_dir / f).exists():
            shutil.copy2(bundle_dir / f, bdir / f)
    if with_onnx_in_bundle and not (bdir / "model.onnx").exists():
        os.link(mdir / "model.onnx", bdir / "model.onnx")      # жёсткая ссылка: без второй копии 112 МБ


def write_config(serving: Path, versions: list[str], kind: str = "KIND_CPU") -> Path:
    txt = TEMPLATE.read_text(encoding="utf-8").replace("{VERSIONS}", ", ".join(sorted(set(versions), key=int)))
    p = serving / "triton_repo" / TRITON_MODEL / "config.pbtxt"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(txt.replace("{KIND}", kind), encoding="utf-8")
    return p


def triton_load(url: str, versions: list[str], timeout: float = 120) -> None:
    import httpx

    r = httpx.post(f"{url}/v2/repository/models/{TRITON_MODEL}/load", timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"Triton load: {r.status_code} {r.text[:300]}")
    t0 = time.time()
    for v in versions:
        while httpx.get(f"{url}/v2/models/{TRITON_MODEL}/versions/{v}/ready", timeout=5).status_code != 200:
            if time.time() - t0 > timeout:
                raise TimeoutError(f"версия {v} не готова за {timeout} с")
            time.sleep(0.5)


def write_routing(serving: Path, stable: str, canary: str | None = None, weight: float = 0.0) -> dict:
    d = {"stable": stable, "canary": canary if canary and canary != stable else None,
         "canary_weight": weight if canary and canary != stable else 0.0, "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}
    tmp = serving / "routing.json.tmp"
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(serving / "routing.json")          # rename атомарен: сервис не прочитает полуфайл
    return d


def deploy(serving: Path = DEFAULT_SERVING, triton_url: str | None = None, canary_weight: float = 0.0,
           versions: dict[str, Path] | None = None, stable: str | None = None, canary: str | None = None,
           with_onnx_in_bundle: bool = False, kind: str = "KIND_CPU", log=print, drain_s: float = 2.0) -> dict:
    """versions — {номер: каталог пакета} без MLflow (тесты); stable/canary без versions — номера версий в реестре
    (Helm-хук model-sync); иначе версии берутся по алиасам champion/challenger."""
    serving.mkdir(parents=True, exist_ok=True)
    if versions is None and stable:
        from mlops.tracking import download_bundle

        versions = {v: download_bundle(v, RUNS / "registry_cache" / f"v{v}") for v in {stable, canary} - {None, ""}}
    if versions is None:
        from mlops.tracking import download_bundle, version_by_alias

        stable = version_by_alias("champion").version
        canary = None
        if canary_weight > 0:
            try:
                canary = version_by_alias("challenger").version
            except Exception:                     # нет алиаса challenger — канарейки нет
                canary = None
        versions = {}
        for v in {stable, canary} - {None}:
            versions[v] = download_bundle(v, RUNS / "registry_cache" / f"v{v}")
            log(f"  реестр: {MODEL_NAME} v{v} → {versions[v]}")
    for v, d in versions.items():
        materialize(str(v), Path(d), serving, with_onnx_in_bundle)
    served = [str(stable)] + ([str(canary)] if canary and canary != stable else [])
    # Без простоя: сначала загрузить новые версии, НЕ выгружая те, что сейчас в маршрутизации; переключить
    # routing.json; дать сервису перечитать его; только потом выгрузить старые (второй load с узкой политикой).
    old = []
    if (serving / "routing.json").exists():
        d = json.loads((serving / "routing.json").read_text(encoding="utf-8"))
        old = [str(v) for v in (d.get("stable"), d.get("canary")) if v]
    keep = served + [v for v in old if v not in served and (serving / "triton_repo" / TRITON_MODEL / v).exists()]
    write_config(serving, keep, kind)
    if triton_url:
        t0 = time.time()
        triton_load(triton_url, keep)
        log(f"  Triton: загружены версии {keep} за {time.time() - t0:.1f} с")
    r = write_routing(serving, str(stable), str(canary) if canary else None, canary_weight)
    log(f"  routing.json: {r}")
    if keep != served:
        time.sleep(drain_s)                       # сервис сверяет mtime routing.json на каждом запросе
        write_config(serving, served, kind)
        if triton_url:
            triton_load(triton_url, served)
        log(f"  Triton: выгружены {[v for v in keep if v not in served]} (после переключения маршрутизации)")
    return r


def status(serving: Path, triton_url: str | None) -> str:
    lines = [f"routing.json: {json.loads((serving / 'routing.json').read_text())}"]
    if triton_url:
        import httpx
        idx = httpx.post(f"{triton_url}/v2/repository/index", json={}, timeout=5).json()
        lines.append("Triton: " + ", ".join(f"{m['name']} v{m.get('version', '?')} {m.get('state', '?')}" for m in idx))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NormaBIM: выкатка классификатора по алиасам MLflow")
    ap.add_argument("--serving", type=Path, default=DEFAULT_SERVING)
    ap.add_argument("--triton", default=os.environ.get("TRITON_URL", "http://127.0.0.1:8100"))
    ap.add_argument("--canary-weight", type=float, default=0.0)
    ap.add_argument("--stable", help="номер версии в реестре вместо алиаса champion (Helm-хук)")
    ap.add_argument("--canary", default="", help="номер версии-канарейки вместо алиаса challenger")
    ap.add_argument("--kind", default="KIND_CPU", choices=["KIND_CPU", "KIND_GPU"])
    ap.add_argument("--no-triton", action="store_true", help="только файлы, без вызова Triton load")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args(argv)
    if a.status:
        print(status(a.serving, a.triton))
        return 0
    deploy(a.serving, None if a.no_triton else a.triton, a.canary_weight, stable=a.stable, canary=a.canary or None,
           kind=a.kind)
    return 0


if __name__ == "__main__":
    sys.exit(main())
