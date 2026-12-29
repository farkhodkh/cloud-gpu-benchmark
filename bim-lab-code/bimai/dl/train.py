"""Переиспользуемый цикл обучения (гл. 18; дальше — гл. 19 и 22).

    cfg = TrainConfig(epochs=12, lr=2e-3, precision="bf16", grad_accum=2, log_dir="runs/ch18/tb/bigru",
                      ckpt_dir="runs/ch18/ckpt/bigru", early_stop_patience=3)
    tr = Trainer(model, cfg, train_loader, val_loader)
    history = tr.fit()                      # обучение + валидация каждую эпоху
    tr = Trainer(model, cfg, train_loader, val_loader, resume="runs/ch18/ckpt/bigru/last.pt")   # продолжить точно

Что умеет:
- устройство auto: cuda → mps → cpu;
- точность fp32 | bf16 | fp16: autocast; для fp16 — GradScaler (масштабирование потерь против underflow);
- накопление градиентов (grad_accum) с правильным делением потерь, в DDP — без лишних all-reduce (no_sync);
- клиппинг нормы градиента; AdamW с weight decay только для матриц; warmup + cosine по шагам оптимизатора;
- checkpoint: модель + оптимизатор + планировщик + scaler + RNG + эпоха → продолжение без расхождений;
- TensorBoard (SummaryWriter), ранняя остановка по метрике валидации, best.pt;
- DDP/FSDP2: пишет логи и checkpoint только rank 0, усредняет потери по процессам.

Батч — словарь тензоров. Ключ "labels" — цели, остальные ключи передаются в model(**inputs). Если модель
возвращает объект с полем .logits (модели Hugging Face, гл. 19), берётся оно.
"""
from __future__ import annotations

import contextlib
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.optim.lr_scheduler import LambdaLR

PRECISIONS = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}


# ---------------------------------------------------------------- устройство, сиды, RNG


def resolve_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Сиды всех генераторов. deterministic=True — ещё и детерминированные ядра (медленнее; лаба 18.3)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)                       # CPU, CUDA (все карты) и MPS
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # требование cuBLAS для детерминизма
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False        # True ускоряет свёртки фиксированной формы, но выбор ядра случаен


def get_rng_state() -> dict:
    """Все генераторы случайности в виде, который читает torch.load(weights_only=True)."""
    py = random.getstate()
    np_state = np.random.get_state()
    st = {"python": py, "numpy": {"keys": torch.from_numpy(np_state[1].astype(np.int64)), "pos": int(np_state[2]),
                                  "has_gauss": int(np_state[3]), "cached": float(np_state[4])},
          "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        st["mps"] = torch.mps.get_rng_state()
    return st


def set_rng_state(st: dict) -> None:
    v, keys, g = st["python"]
    random.setstate((v, tuple(keys), g))
    n = st["numpy"]
    np.random.set_state(("MT19937", n["keys"].numpy().astype(np.uint32), n["pos"], n["has_gauss"], n["cached"]))
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])
    if "mps" in st and torch.backends.mps.is_available():
        torch.mps.set_rng_state(st["mps"])


# ---------------------------------------------------------------- планировщик и метрики


def warmup_cosine(optimizer, warmup_steps: int, total_steps: int, min_ratio: float = 0.05) -> LambdaLR:
    """Линейный разогрев 0 → lr за warmup_steps, затем косинус lr → min_ratio·lr к total_steps."""
    def f(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        p = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p))
    return LambdaLR(optimizer, f)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """macro-F1 без sklearn (совпадает с sklearn.metrics.f1_score(average='macro'), проверено в тестах)."""
    f1s = []
    for c in range(n_classes):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        if tp + fp + fn == 0:
            continue
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else 0.0


def is_main_process() -> bool:
    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


# ---------------------------------------------------------------- конфиг и Trainer


@dataclass
class TrainConfig:
    epochs: int = 10
    lr: float = 2e-3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    min_lr_ratio: float = 0.05
    grad_accum: int = 1
    clip_norm: float | None = 1.0
    precision: str = "fp32"                  # fp32 | bf16 | fp16
    device: str = "auto"
    seed: int = 18
    deterministic: bool = False
    label_smoothing: float = 0.0
    log_dir: str | None = None
    ckpt_dir: str | None = None
    early_stop_patience: int | None = None
    monitor: str = "macro_f1"                # метрика валидации; больше — лучше
    log_every: int = 20                      # шагов оптимизатора между записями в TensorBoard
    max_steps: int | None = None             # оборвать раньше (бенчмарки, профилирование)
    n_classes: int = 6
    verbose: bool = True
    extra: dict = field(default_factory=dict)


class Trainer:
    def __init__(self, model: nn.Module, cfg: TrainConfig, train_loader, val_loader=None,
                 optimizer: torch.optim.Optimizer | None = None, loss_fn: Callable | None = None,
                 resume: str | Path | None = None):
        if cfg.precision not in PRECISIONS:
            raise ValueError(f"precision: {list(PRECISIONS)}")
        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        self.model = model.to(self.device)
        self.raw_model = getattr(model, "module", model)          # DDP хранит модель в .module
        self.train_loader, self.val_loader = train_loader, val_loader
        self.loss_fn = loss_fn or nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
        self.optimizer = optimizer or self._make_optimizer()
        steps_per_epoch = math.ceil(len(train_loader) / cfg.grad_accum)
        self.total_steps = steps_per_epoch * cfg.epochs
        self.scheduler = warmup_cosine(self.optimizer, int(cfg.warmup_ratio * self.total_steps), self.total_steps,
                                       cfg.min_lr_ratio)
        self.amp_dtype = PRECISIONS[cfg.precision]
        # GradScaler нужен только для fp16: у bf16 тот же диапазон, что у fp32, underflow градиентов нет
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=cfg.precision == "fp16")
        self.epoch, self.global_step, self.best, self.bad_epochs = 0, 0, -math.inf, 0
        self.history: list[dict] = []
        self.grad_norms: list[float] = []                         # норма градиента ДО клиппинга, по шагам
        self.main = is_main_process()
        self.writer = None
        if cfg.log_dir and self.main:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(cfg.log_dir)
        if resume:
            self.load_checkpoint(resume)

    # ------------------------------------------------------------ части шага
    def _make_optimizer(self) -> torch.optim.Optimizer:
        decay, no_decay = [], []
        for n, p in self.model.named_parameters():
            if p.requires_grad:
                (decay if p.ndim >= 2 and "emb" not in n and "tok" not in n and "pos" not in n else no_decay).append(p)
        return torch.optim.AdamW([{"params": decay, "weight_decay": self.cfg.weight_decay},
                                  {"params": no_decay, "weight_decay": 0.0}], lr=self.cfg.lr)

    def autocast(self):
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(self.device.type, dtype=self.amp_dtype)

    def _to_device(self, batch: dict) -> dict:
        nb = self.device.type == "cuda"
        return {k: v.to(self.device, non_blocking=nb) if torch.is_tensor(v) else v for k, v in batch.items()}

    def forward(self, batch: dict) -> torch.Tensor:
        inputs = {k: v for k, v in batch.items() if k != "labels"}
        out = self.model(**inputs)
        return getattr(out, "logits", out)

    def _no_sync(self, sync: bool):
        """При накоплении в DDP синхронизировать градиенты только на последнем микробатче группы."""
        if sync:
            return contextlib.nullcontext()
        if hasattr(self.model, "no_sync"):                         # DDP
            return self.model.no_sync()
        if hasattr(self.model, "set_requires_gradient_sync"):      # FSDP2
            self.model.set_requires_gradient_sync(False)
        return contextlib.nullcontext()

    def _sync(self, t: torch.Tensor) -> torch.Tensor:
        if dist.is_available() and dist.is_initialized():
            t = t.clone()
            dist.all_reduce(t)
            t /= dist.get_world_size()
        return t

    # ------------------------------------------------------------ обучение
    def train_one_epoch(self) -> dict:
        cfg, acc = self.cfg, self.cfg.grad_accum
        self.model.train()
        sampler = getattr(self.train_loader, "sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(self.epoch)                       # порядок данных зависит только от эпохи
        n_batches = len(self.train_loader)
        loss_sum = torch.zeros((), device=self.device)
        n_seen, t0, gnorm = 0, time.perf_counter(), float("nan")
        self.optimizer.zero_grad(set_to_none=True)
        for i, batch in enumerate(self.train_loader):
            batch = self._to_device(batch)
            group = i // acc
            group_size = min(acc, n_batches - group * acc)       # последняя группа может быть короче
            last = (i + 1) % acc == 0 or i + 1 == n_batches
            with self._no_sync(last):
                if last and hasattr(self.model, "set_requires_gradient_sync"):
                    self.model.set_requires_gradient_sync(True)
                with self.autocast():
                    logits = self.forward(batch)
                loss = self.loss_fn(logits.float(), batch["labels"])   # потери считаем в fp32
                self.scaler.scale(loss / group_size).backward()
            loss_sum += loss.detach() * len(batch["labels"])
            n_seen += len(batch["labels"])
            if not last:
                continue
            self.scaler.unscale_(self.optimizer)                # клиппинг — по настоящим, немасштабированным град.
            if cfg.clip_norm:
                gnorm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.clip_norm))
            else:
                gnorm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), float("inf")))  # только замер
            self.grad_norms.append(gnorm)
            self.scaler.step(self.optimizer)                    # при inf/nan в fp16 шаг пропускается
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            self.scheduler.step()
            self.global_step += 1
            if self.writer and self.global_step % cfg.log_every == 0:
                self.writer.add_scalar("train/loss", loss.item(), self.global_step)
                self.writer.add_scalar("train/lr", self.scheduler.get_last_lr()[0], self.global_step)
                self.writer.add_scalar("train/grad_norm", gnorm, self.global_step)
                if self.scaler.is_enabled():
                    self.writer.add_scalar("train/loss_scale", self.scaler.get_scale(), self.global_step)
            if cfg.max_steps and self.global_step >= cfg.max_steps:
                break
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elif self.device.type == "mps":
            torch.mps.synchronize()
        dt = time.perf_counter() - t0
        mean_loss = self._sync(loss_sum / max(n_seen, 1)).item()
        return {"train_loss": mean_loss, "lr": self.scheduler.get_last_lr()[0], "grad_norm": gnorm,
                "samples_per_s": n_seen / dt, "epoch_time_s": dt}

    @torch.inference_mode()
    def evaluate(self, loader=None) -> dict:
        """eval() выключает dropout; inference_mode — не строит граф и не хранит активации для backward."""
        loader = loader or self.val_loader
        model = self.raw_model
        was_training = model.training
        model.eval()
        losses, preds, ys, probs = [], [], [], []
        for batch in loader:
            batch = self._to_device(batch)
            with self.autocast():
                inputs = {k: v for k, v in batch.items() if k != "labels"}
                out = model(**inputs)
                logits = getattr(out, "logits", out).float()
            losses.append(nn.functional.cross_entropy(logits, batch["labels"], reduction="sum").item())
            probs.append(logits.softmax(-1).cpu())
            preds.append(logits.argmax(-1).cpu())
            ys.append(batch["labels"].cpu())
        model.train(was_training)
        y, p = torch.cat(ys).numpy(), torch.cat(preds).numpy()
        return {"loss": sum(losses) / len(y), "accuracy": float((y == p).mean()),
                "macro_f1": macro_f1(y, p, self.cfg.n_classes), "y_true": y, "y_pred": p,
                "probs": torch.cat(probs).numpy()}

    def fit(self, max_epochs: int | None = None) -> list[dict]:
        """Обучает до cfg.epochs. max_epochs — сколько эпох пройти в этом вызове (имитация прерывания, spot-инстанс)."""
        cfg = self.cfg
        stop_at = min(cfg.epochs, self.epoch + max_epochs) if max_epochs else cfg.epochs
        while self.epoch < stop_at:
            tr = self.train_one_epoch()
            row = {"epoch": self.epoch + 1, **tr}
            if self.val_loader is not None:
                ev = self.evaluate()
                row.update({f"val_{k}": v for k, v in ev.items() if k in ("loss", "accuracy", "macro_f1")})
            self.history.append(row)
            if self.writer:
                for k, v in row.items():
                    if k != "epoch" and isinstance(v, float) and math.isfinite(v):
                        self.writer.add_scalar(("val/" + k[4:]) if k.startswith("val_") else f"epoch/{k}", v,
                                               self.epoch + 1)
                self.writer.flush()
            if cfg.verbose and self.main:
                msg = (f"эпоха {row['epoch']:>2}: train_loss {row['train_loss']:.4f}  lr {row['lr']:.2e}  "
                       f"{row['samples_per_s']:.0f} пр/с")
                if "val_loss" in row:
                    msg += f"  | val_loss {row['val_loss']:.4f}  val_acc {row['val_accuracy']:.3f}  " \
                           f"val_F1 {row['val_macro_f1']:.3f}"
                print(msg, flush=True)
            self.epoch += 1
            metric = row.get(f"val_{cfg.monitor}")
            improved = metric is not None and metric > self.best
            if improved:
                self.best, self.bad_epochs = metric, 0
            elif metric is not None:
                self.bad_epochs += 1
            if cfg.ckpt_dir:
                self.save_checkpoint(Path(cfg.ckpt_dir) / "last.pt")
                if improved:
                    self.save_checkpoint(Path(cfg.ckpt_dir) / "best.pt")
            if cfg.early_stop_patience and self.bad_epochs >= cfg.early_stop_patience:
                if cfg.verbose and self.main:
                    print(f"ранняя остановка: {cfg.monitor} не растёт {self.bad_epochs} эпох(и), "
                          f"лучшее {self.best:.4f}", flush=True)
                break
            if cfg.max_steps and self.global_step >= cfg.max_steps:
                break
        if self.writer:
            self.writer.flush()
        return self.history

    # ------------------------------------------------------------ checkpoint
    def state_dict(self) -> dict:
        return {"model": self.raw_model.state_dict(), "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(), "scaler": self.scaler.state_dict(),
                "epoch": self.epoch, "global_step": self.global_step, "best": self.best,
                "bad_epochs": self.bad_epochs, "history": self.history,
                "config": {k: v for k, v in asdict(self.cfg).items() if k != "extra"},
                "rng": get_rng_state(), "torch_version": str(torch.__version__)}

    def save_checkpoint(self, path: str | Path) -> None:
        if not self.main:
            return
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(self.state_dict(), tmp)
        tmp.replace(path)                         # атомарно: обрыв во время записи не портит прошлый checkpoint

    def load_checkpoint(self, path: str | Path, restore_rng: bool = True) -> None:
        # weights_only=True (по умолчанию с PyTorch 2.6): загрузка не исполняет произвольный код из файла
        ck = torch.load(path, map_location=self.device, weights_only=True)
        self.raw_model.load_state_dict(ck["model"])
        self.optimizer.load_state_dict(ck["optimizer"])
        self.scheduler.load_state_dict(ck["scheduler"])
        self.scaler.load_state_dict(ck["scaler"])
        self.epoch, self.global_step = ck["epoch"], ck["global_step"]
        self.best, self.bad_epochs, self.history = ck["best"], ck["bad_epochs"], ck["history"]
        if restore_rng:
            rng = ck["rng"]
            rng["torch"] = rng["torch"].cpu()
            if "mps" in rng:
                rng["mps"] = rng["mps"].cpu()
            if "cuda" in rng:
                rng["cuda"] = [s.cpu() for s in rng["cuda"]]
            set_rng_state(rng)
