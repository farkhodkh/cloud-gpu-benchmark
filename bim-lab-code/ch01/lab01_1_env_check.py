# ch01/lab01_1_env_check.py
"""Лаба 01.1. Проверка стенда: Python, PyTorch, ускоритель (CUDA / MPS / CPU), видеокарты из nvidia-smi.

    python ch01/lab01_1_env_check.py
Отчёт сохраняется в runs/ch01/env.json — приложите его, когда спрашиваете о проблеме со стендом.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from bimai.hw import env_report, precision_features  # noqa: E402


def matmul_tflops(device: str, n: int = 8192, dtype=torch.float32, repeats: int = 20) -> float:
    """Грубый замер скорости матричного умножения n×n — проверка, что ускоритель реально считает."""
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)
    sync = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get(device, lambda: None)
    a @ b
    sync()                                               # прогрев: первая операция включает компиляцию ядер
    t0 = time.perf_counter()
    for _ in range(repeats):
        a @ b
    sync()
    dt = (time.perf_counter() - t0) / repeats
    return 2 * n**3 / dt / 1e12


def main() -> None:
    rep = env_report()
    print("=== Окружение ===")
    for k in ("python", "platform", "torch", "torch_cuda_build", "transformers", "sentence_transformers",
              "accelerate", "vllm"):
        print(f"{k:22s} {rep.get(k)}")
    print(f"{'устройство':22s} {rep['device']}  (cuda={rep.get('cuda_available')}, mps={rep.get('mps_available')})")

    print("\n=== Видеокарты (nvidia-smi) ===")
    if rep["nvidia_smi"]:
        for g in rep["nvidia_smi"]:
            feats = precision_features(g["compute_cap"]) if g["compute_cap"] else {}
            print(f"GPU{g['index']}: {g['name']}, {g['memory_total_mib'] / 1024:.0f} ГиБ, драйвер {g['driver_version']}, "
                  f"CC {g['compute_cap']}, форматы: {[k for k, v in feats.items() if v]}")
    else:
        print("nvidia-smi не найден: NVIDIA GPU нет (Mac или CPU-машина). Лабы курса пойдут на MPS/CPU.")

    print("\n=== Замер matmul 8192×8192 ===")
    devices = ["cpu"] + ([rep["device"]] if rep["device"] != "cpu" else [])
    for dev in devices:
        dtypes = [torch.float32] + ([torch.float16, torch.bfloat16] if dev != "cpu" else [])
        for dt in dtypes:
            print(f"{dev:5s} {str(dt).replace('torch.', ''):8s} {matmul_tflops(dev, dtype=dt):6.2f} TFLOPS")

    out = Path("runs/ch01")
    out.mkdir(parents=True, exist_ok=True)
    (out / "env.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nотчёт: {out / 'env.json'}")


if __name__ == "__main__":
    main()
