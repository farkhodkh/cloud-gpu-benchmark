"""Отчёт оценки: report.json (для машин и сравнения) + report.md (для людей, ревью и пулл-реквестов)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

TITLES = {"calc": "Расчётные функции против оракула", "retrieval": "Поиск по нормам", "parser": "Разбор запросов",
          "rag": "Ответы RAG", "spec": "Спецификация (build_spec) по 10 городам", "e2e": "Сквозной конвейер",
          "judge": "LLM-as-judge против разметки", "guard": "Входной фильтр"}


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.3f}"
    if isinstance(v, (list, dict)):
        s = json.dumps(v, ensure_ascii=False)
        return s if len(s) < 160 else s[:157] + "…"
    return str(v)


def to_markdown(report: dict[str, Any]) -> str:
    m = report["meta"]
    out = ["# Отчёт оценки NormaBIM", "", f"Запуск: {m['started']}, {m.get('seconds', '?')} с. Конфигурация: "
           f"`{json.dumps(m['config'], ensure_ascii=False)}`", "",
           f"Эталоны (sha256[:12]): " + ", ".join(f"{k} `{v}`" for k, v in m["golden"].items()),
           f"Оракул: {m['pinned']}. Промпты: " + ", ".join(f"{k}@{v}" for k, v in m["prompts"].items()), ""]
    for sec, title in TITLES.items():
        if sec not in report:
            continue
        out += [f"## {title}", "", "| метрика | значение |", "|---|---|"]
        for k, v in report[sec].items():
            if k.startswith("_"):
                continue
            if isinstance(v, dict) and sec == "guard":
                for k2, v2 in v.items():
                    out.append(f"| {k}.{k2} | {_fmt(v2)} |")
            else:
                out.append(f"| {k} | {_fmt(v)} |")
        out.append("")
    return "\n".join(out)


def write_report(report: dict[str, Any], out_dir: str | Path, name: str = "report") -> tuple[Path, Path]:
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    pj, pm = d / f"{name}.json", d / f"{name}.md"
    pj.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    pm.write_text(to_markdown(report), encoding="utf-8")
    return pj, pm
