"""Публикация модели и датасета на Hugging Face Hub: приватный репозиторий, коммит, тег версии.

В КУРСЕ НЕ ЗАПУСКАЛОСЬ (нужен аккаунт HF и токен с правом записи). По умолчанию — сухой прогон: проверяет папку
и печатает план, в сеть не ходит. Настоящая публикация — только с --push и токеном в переменной окружения.

    python -m bimai.hf.publish runs/ch19/intent-classifier --repo <you>/normabim-intent --tag v1.0.0          # план
    HF_TOKEN=hf_... python -m bimai.hf.publish runs/ch19/intent-classifier --repo <you>/normabim-intent \
        --tag v1.0.0 --push                                                                                     # запись

Токен: fine-grained, право write ТОЛЬКО на этот репозиторий (или организацию), отдельный от read-токена
облачного инстанса. Никогда не передавайте токен аргументом командной строки: он попадёт в историю shell и ps.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REQUIRED = ("config.json", "model.safetensors", "tokenizer.json", "README.md")
FORBIDDEN = ("*.bin", "*.pt", "*.pth", "*.pkl", "*.ckpt", "checkpoint-*/**", "optimizer.pt", ".env", "*.env")


def check_folder(folder: Path) -> list[str]:
    """Что не так с папкой перед публикацией (пустой список — всё хорошо)."""
    problems = [f"нет {f}" for f in REQUIRED if not (folder / f).exists()]
    for pat in ("*.bin", "*.pt", "*.pkl"):
        problems += [f"pickle-файл {p.name}: публикуем только safetensors" for p in folder.glob(pat)]
    readme = folder / "README.md"
    if readme.exists() and "model-index" not in readme.read_text(encoding="utf-8"):
        problems.append("в README.md нет model-index (результаты оценки)")
    return problems


def plan(folder: Path, repo_id: str, tag: str | None, private: bool = True, repo_type: str = "model") -> dict:
    files = sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())
    metrics = {}
    if (folder / "metrics.json").exists():
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8")).get("metrics", {})
    msg = f"NormaBIM intent classifier: test macro-F1 {metrics.get('test_macro_f1', float('nan')):.4f}"
    return {"repo_id": repo_id, "repo_type": repo_type, "private": private, "tag": tag, "files": files,
            "ignore_patterns": list(FORBIDDEN), "commit_message": msg,
            "size_mb": round(sum((folder / f).stat().st_size for f in files) / 1e6, 1)}


def push(p: dict, folder: Path) -> str:
    """create_repo(private) → upload_folder (один коммит) → create_tag. Возвращает sha коммита."""
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN не задан: export HF_TOKEN=... (fine-grained, write на один репозиторий)")
    api = HfApi(token=token)
    api.create_repo(p["repo_id"], repo_type=p["repo_type"], private=p["private"], exist_ok=True)
    info = api.upload_folder(repo_id=p["repo_id"], repo_type=p["repo_type"], folder_path=str(folder),
                             commit_message=p["commit_message"], ignore_patterns=p["ignore_patterns"])
    if p["tag"]:
        api.create_tag(p["repo_id"], repo_type=p["repo_type"], tag=p["tag"], revision=info.oid,
                       tag_message=p["commit_message"])
    return info.oid


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Публикация на Hugging Face Hub (по умолчанию — только план)")
    ap.add_argument("folder", type=Path)
    ap.add_argument("--repo", required=True, help="<user или org>/<имя>")
    ap.add_argument("--tag", default=None, help="версия, например v1.0.0")
    ap.add_argument("--repo-type", default="model", choices=["model", "dataset"])
    ap.add_argument("--public", action="store_true", help="по умолчанию репозиторий приватный")
    ap.add_argument("--push", action="store_true", help="действительно опубликовать (нужен HF_TOKEN)")
    a = ap.parse_args(argv)
    problems = check_folder(a.folder) if a.repo_type == "model" else []
    p = plan(a.folder, a.repo, a.tag, private=not a.public, repo_type=a.repo_type)
    print(json.dumps({k: v for k, v in p.items() if k != "files"}, ensure_ascii=False, indent=1))
    print("файлы:", ", ".join(p["files"]))
    if problems:
        print("ПРОБЛЕМЫ:", *problems, sep="\n  - ")
        return 1
    if not a.push:
        print("сухой прогон: ничего не отправлено (добавьте --push и HF_TOKEN для публикации)")
        return 0
    sha = push(p, a.folder)
    print(f"опубликовано: https://huggingface.co/{a.repo} @ {sha[:12]} tag={a.tag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
