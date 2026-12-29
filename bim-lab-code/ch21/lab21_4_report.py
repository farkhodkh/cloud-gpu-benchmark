# ch21/lab21_4_report.py
"""Лаб 21.4. Benchmark Report: собираем JSON-результаты всех бэкендов (лабы 21.1–21.3, 20.3, 20.5)
в один markdown-отчёт. На Mac заполнены строки PyTorch / ORT CPU / CoreML / Triton CPU; GPU-строки появятся,
когда в runs/ch21/results окажутся файлы gpu_*.json и triton_gpu_*.json из облака (rsync обратно на Mac)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.trt.bench import load_rows
from bimai.trt.report import main

RESULTS = Path("runs/ch21/results")
rows = load_rows([RESULTS])
print(f"файлов: {len(list(RESULTS.glob('*.json')))}, строк: {len(rows)}; бэкенды: "
      f"{sorted({r['backend'] for r in rows})}\n")
main([str(RESULTS), "--out", "runs/ch21/BENCHMARK.md", "--batch", "20", "--seq", "128"])
