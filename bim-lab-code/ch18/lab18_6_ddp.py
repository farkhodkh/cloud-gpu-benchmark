# ch18/lab18_6_ddp.py
"""Лаба 18.6. Распределённое обучение: torchrun + DDP на 2 процессах CPU (gloo) и FSDP2 (fully_shard).

Скрипт сам запускает torchrun три раза и сравнивает результаты:
    1 процесс (батч 64)  |  DDP, 2 процесса × батч 32 (глобальный 64)  |  FSDP2, 2 процесса × 32

На macOS torchrun по умолчанию пытается разрешить имя хоста (IPv6) и может зависнуть. Поэтому явно:
rendezvous на 127.0.0.1 и GLOO_SOCKET_IFNAME=lo0. На Linux-инстансе достаточно `torchrun --standalone`.

    python ch18/lab18_6_ddp.py            # ~1–3 мин на CPU
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

OUT = Path("runs/ch18/ddp")
TORCHRUN = str(Path(sys.executable).with_name("torchrun"))


def launch(nproc: int, strategy: str, batch: int, epochs: int, threads: int, port: int) -> tuple[dict, float, str]:
    env = dict(os.environ)
    if sys.platform == "darwin":
        env["GLOO_SOCKET_IFNAME"] = "lo0"
    cmd = [TORCHRUN, "--nnodes=1", f"--nproc_per_node={nproc}", "--rdzv-backend=c10d",
           f"--rdzv-endpoint=127.0.0.1:{port}", "--local-addr=127.0.0.1",
           "-m", "bimai.dl.ddp_train", "--strategy", strategy, "--epochs", str(epochs),
           "--batch-per-rank", str(batch), "--threads", str(threads), "--out", str(OUT)]
    print("$ " + " ".join(Path(c).name if i == 0 else c for i, c in enumerate(cmd)), flush=True)
    t = time.perf_counter()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    wall = time.perf_counter() - t
    lines = [ln for ln in (p.stdout + p.stderr).splitlines()
             if ln.startswith(("[rank", "эпоха", "контрольные", "ИТОГ", "Traceback")) or "Error" in ln]
    for ln in lines:
        if not ln.startswith("[rank0]:W") and not ln.startswith("[rank1]:W"):
            print("   " + ln)
    if p.returncode != 0:
        raise SystemExit(f"torchrun завершился с кодом {p.returncode}:\n{p.stderr[-2000:]}")
    res = json.loads(Path(OUT, f"result-{strategy}-w{nproc}.json").read_text())
    return res, wall, p.stdout


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ncpu = os.cpu_count() or 4
    epochs = 6
    print(f"CPU ядер: {ncpu}; один процесс — {ncpu} потоков, при 2 процессах — по {ncpu // 2} "
          f"(torchrun сам ставит OMP_NUM_THREADS=1)\n")
    r1, w1, _ = launch(1, "ddp", 64, epochs, ncpu, 29531)
    print()
    r2, w2, _ = launch(2, "ddp", 32, epochs, ncpu // 2, 29532)
    print()
    r3, w3, _ = launch(2, "fsdp", 32, epochs, ncpu // 2, 29533)
    print(f"\n{'запуск':<26}{'обучение, с':>12}{'всего, с':>10}{'val F1':>8}{'test F1':>9}")
    for name, r, w in (("1 процесс, батч 64", r1, w1), ("DDP 2×32 (gloo)", r2, w2), ("FSDP2 2×32 (gloo)", r3, w3)):
        print(f"{name:<26}{r['wall_s']:>12.1f}{w:>10.1f}{r['val_macro_f1']:>8.3f}{r['test_macro_f1']:>9.3f}")
    print(f"\nобучение DDP / 1 процесс: ×{r1['wall_s'] / r2['wall_s']:.2f}; FSDP2 / DDP: ×{r2['wall_s'] / r3['wall_s']:.2f}")
    print("глобальный батч один и тот же (64); DDP и FSDP2 дают одинаковые потери по эпохам — это одна и та же математика.")
    print("«всего» больше «обучения»: старт процессов, rendezvous, импорт torch и сборка данных в каждом процессе.")


if __name__ == "__main__":
    main()
