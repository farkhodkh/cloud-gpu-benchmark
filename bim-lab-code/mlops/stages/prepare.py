"""Шаг prepare: размеченный датасет (под DVC) → проверка контракта → Parquet-выгрузки для обучения.

    python -m mlops.stages.prepare

Отличие от `python -m bimai.ds.prepare` (гл. 17): там датасет СОБИРАЕТСЯ генератором из шаблонов. Здесь вход —
готовый размеченный файл `bimai/data/intents/intents.jsonl`, версия которого хранится в DVC. В жизни он растёт
за счёт разметки и обратной связи пользователей, а не генератора; конвейер обязан проверить его (схема, дубли,
утечки между сплитами) и только потом отдавать в обучение. Проверки и выгрузки — те же функции гл. 17.
"""
from __future__ import annotations

import json
import sys

from bimai.ds.prepare import export_hf, sha256_file, to_frame, write_parquet
from bimai.ds.validate import DatasetError, validate_intents
from mlops import load_params, write_json
from mlops.stages import PREPARED, SOURCE


def main() -> int:
    p = load_params()["prepare"]
    rows = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines() if line.strip()]
    try:
        report = validate_intents(rows, threshold=p["near_dup_threshold"])
    except DatasetError as e:                        # плохие данные не проходят дальше — шаг падает, DVC стоп
        print(e, file=sys.stderr)
        return 2
    df = to_frame(rows)
    PREPARED.mkdir(parents=True, exist_ok=True)
    write_parquet(df, PREPARED / "intents.parquet")
    files = [PREPARED / "intents.parquet", *export_hf(df, PREPARED)]
    manifest = {
        "source": str(SOURCE), "source_sha256": sha256_file(SOURCE), "rows": len(rows),
        "splits": report["splits"], "sources": report["sources"],
        "near_dup_pairs": report["near_dup_pairs"], "near_dup_threshold": p["near_dup_threshold"],
        "files": {str(f.relative_to(PREPARED)): sha256_file(f) for f in files},
    }
    write_json(PREPARED / "manifest.json", manifest)
    print(f"prepare: {len(rows)} строк {report['splits']}, sha256 источника {manifest['source_sha256'][:12]}…")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
