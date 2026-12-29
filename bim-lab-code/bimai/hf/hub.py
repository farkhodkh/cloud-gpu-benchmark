"""Hub: скачивание с закреплённой ревизией, кэш, офлайн-режим, разбор safetensors без загрузки весов.

    path = fetch()                                    # rubert-tiny2 @ BASE_REVISION, только нужные файлы
    info = safetensors_summary(path / "model.safetensors")
"""
from __future__ import annotations

import json
import os
import struct
from collections import Counter
from pathlib import Path

from bimai.hf import BASE_ALLOW, BASE_MODEL, BASE_REVISION

DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1,
               "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}


def fetch(repo_id: str = BASE_MODEL, revision: str = BASE_REVISION, allow_patterns: list[str] | None = None,
          cache_dir: str | Path | None = None, local_files_only: bool = False) -> Path:
    """snapshot_download с закреплённым коммитом. Возвращает папку снапшота в кэше HF_HOME/hub."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id, revision=revision, allow_patterns=allow_patterns or BASE_ALLOW,
                                  cache_dir=cache_dir, local_files_only=local_files_only))


def read_safetensors_header(path: str | Path) -> dict:
    """Формат safetensors: 8 байт little-endian u64 = длина заголовка N, затем N байт JSON, затем сырые тензоры.
    Читаем только заголовок — ни одного байта весов и никакого исполнения кода (в отличие от pickle)."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n))


def safetensors_summary(path: str | Path) -> dict:
    header = read_safetensors_header(path)
    meta = header.pop("__metadata__", {})
    dtypes: Counter = Counter()
    n_params = 0
    for t in header.values():
        n = 1
        for d in t["shape"]:
            n *= d
        n_params += n
        dtypes[t["dtype"]] += n
    biggest = sorted(header.items(), key=lambda kv: -_numel(kv[1]["shape"]))[:3]
    return {"tensors": len(header), "params": n_params, "dtypes": dict(dtypes), "metadata": meta,
            "bytes_on_disk": Path(path).stat().st_size,
            "biggest": [(k, v["dtype"], v["shape"]) for k, v in biggest]}


def _numel(shape: list[int]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def cache_report(repo_id: str = BASE_MODEL) -> list[dict]:
    """Что лежит в кэше по репозиторию: ревизии, размер, файлы (scan_cache_dir)."""
    from huggingface_hub import scan_cache_dir

    out = []
    for repo in scan_cache_dir().repos:
        if repo.repo_id != repo_id:
            continue
        for rev in repo.revisions:
            out.append({"commit": rev.commit_hash, "refs": sorted(rev.refs), "size_mb": round(rev.size_on_disk / 1e6, 1),
                        "files": sorted(f.file_name for f in rev.files)})
    return out


def hf_env() -> dict[str, str | None]:
    """Переменные, которые управляют кэшем и сетью. На облачном инстансе HF_HOME — на постоянном томе."""
    from huggingface_hub import constants

    return {"HF_HOME": constants.HF_HOME, "HF_HUB_CACHE": constants.HF_HUB_CACHE,
            "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"), "HF_TOKEN set": str(bool(os.environ.get("HF_TOKEN")))}
