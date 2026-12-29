"""Распределённое обучение классификатора намерений: DDP и FSDP2 (гл. 18, лаба 18.6).

Запуск всегда через torchrun — он стартует N процессов и задаёт им RANK, LOCAL_RANK, WORLD_SIZE, MASTER_ADDR/PORT:

    # Mac / любой CPU: 2 процесса, бэкенд gloo
    torchrun --standalone --nproc_per_node=2 -m bimai.dl.ddp_train --strategy ddp --epochs 4
    # облако, 2×GPU: бэкенд NCCL, по процессу на карту
    torchrun --standalone --nproc_per_node=2 -m bimai.dl.ddp_train --strategy ddp --precision bf16 --epochs 8
    # FSDP2: параметры, градиенты и состояние оптимизатора делятся между процессами
    torchrun --standalone --nproc_per_node=2 -m bimai.dl.ddp_train --strategy fsdp --epochs 4

Глобальный батч = batch_per_rank × WORLD_SIZE × grad_accum. Лаба 18.6 сравнивает запуск на 1 и 2 процессах.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from bimai.dl.data import make_intent_loaders
from bimai.dl.models import build_model, count_parameters
from bimai.dl.train import Trainer, TrainConfig, seed_everything


def setup() -> tuple[int, int, int, torch.device]:
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local)
        device, backend = torch.device("cuda", local), "nccl"     # NCCL: GPU↔GPU по NVLink/PCIe
    else:
        device, backend = torch.device("cpu"), "gloo"             # gloo: CPU, работает и на macOS
    if world > 1:
        dist.init_process_group(backend=backend, device_id=device if backend == "nccl" else None)
    return rank, world, local, device


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=["ddp", "fsdp"], default="ddp")
    ap.add_argument("--model", default="transformer")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-per-rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--precision", default="fp32")
    ap.add_argument("--threads", type=int, default=0, help="потоков на процесс (torchrun ставит OMP_NUM_THREADS=1)")
    ap.add_argument("--out", default="runs/ch18/ddp")
    a = ap.parse_args(argv)

    rank, world, local, device = setup()
    if a.threads:
        torch.set_num_threads(a.threads)
    seed_everything(18)                                   # одинаковая инициализация весов на всех рангах
    vocab, loaders = make_intent_loaders(batch_size=a.batch_per_rank)
    train_ds = loaders["train"].dataset
    # DistributedSampler: каждый ранг видит свою 1/world часть эпохи; set_epoch меняет перемешивание
    sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True, seed=18) if world > 1 \
        else loaders["train"].sampler
    train_loader = DataLoader(train_ds, batch_size=a.batch_per_rank, sampler=sampler,
                              collate_fn=loaders["train"].collate_fn)

    model = build_model(a.model, len(vocab), token_dropout=0.1).to(device)
    n_params = count_parameters(model)
    if world > 1 and a.strategy == "ddp":
        model = DDP(model, device_ids=[local] if device.type == "cuda" else None)
    elif world > 1 and a.strategy == "fsdp":
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        mesh = init_device_mesh(device.type, (world,))
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32) \
            if a.precision == "bf16" else MixedPrecisionPolicy()
        for layer in model.encoder.layers:                # сначала — блоки, потом корень: свои all-gather на блок
            fully_shard(layer, mesh=mesh, mp_policy=mp)
        fully_shard(model, mesh=mesh, mp_policy=mp)
        # с FSDP2 точность задаёт mp_policy, autocast не нужен
        a.precision = "fp32"

    cfg = TrainConfig(epochs=a.epochs, lr=a.lr, precision=a.precision, device=str(device),
                      log_dir=f"{a.out}/tb-{a.strategy}-w{world}" if rank == 0 else None, verbose=True)
    tr = Trainer(model, cfg, train_loader, loaders["val"])
    if rank == 0:
        print(f"[rank 0] strategy={a.strategy} world={world} backend={dist.get_backend() if world > 1 else '-'} "
              f"device={device} params={n_params:,} batch/rank={a.batch_per_rank} "
              f"глобальный батч={a.batch_per_rank * world} шагов/эпоху={len(train_loader)} "
              f"потоков={torch.get_num_threads()}", flush=True)
    if world > 1 and a.strategy == "fsdp":
        local_numel = sum(p.to_local().numel() for p in model.parameters())
        print(f"[rank {rank}] FSDP2: локально хранится {local_numel:,} из {n_params:,} параметров", flush=True)

    t0 = time.perf_counter()
    tr.fit()
    wall = time.perf_counter() - t0
    test = tr.evaluate(loaders["test"])                   # FSDP: forward коллективный — вызывают все ранги

    # проверка DDP: после all-reduce градиентов веса на всех рангах совпадают
    if world > 1 and a.strategy == "ddp":
        s = torch.stack([p.detach().double().sum() for p in model.parameters()]).sum().reshape(1).to(device)
        all_s = [torch.zeros_like(s) for _ in range(world)]
        dist.all_gather(all_s, s)
        if rank == 0:
            print(f"контрольные суммы весов по рангам: {[f'{x.item():.6f}' for x in all_s]}", flush=True)
    full_state = None
    if world > 1 and a.strategy == "fsdp":
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
        full_state = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if rank == 0:
        res = {"strategy": a.strategy, "world": world, "epochs": a.epochs, "wall_s": round(wall, 1),
               "test_macro_f1": round(test["macro_f1"], 4), "test_accuracy": round(test["accuracy"], 4),
               "val_macro_f1": round(tr.history[-1]["val_macro_f1"], 4)}
        if full_state is not None:
            res["fsdp_full_state_tensors"] = len(full_state)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        Path(a.out, f"result-{a.strategy}-w{world}.json").write_text(json.dumps(res, ensure_ascii=False))
        print("ИТОГ " + json.dumps(res, ensure_ascii=False), flush=True)
    if world > 1:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
