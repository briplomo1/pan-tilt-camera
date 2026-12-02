"""The training loop shared by float fine-tuning (float_train.py) and QAT (quantize.py), so both
follow §0.3.5 the same way.

    opt = trainer.optimizer(model, cfg, lr)
    sched = trainer.Schedule(opt, cfg, lr, epochs, steps_per_epoch)
    ema = trainer.EMA(model, cfg["ema_decay"]) if cfg["ema_decay"] else None
    stats = trainer.train_epoch(model, loader, loss_fn, head, opt, sched, ema, amp=cfg["amp"], device=device)

SGD with Nesterov momentum; weight decay on conv / linear weights only (not BN weights or biases);
linear warm-up then cosine decay to lr_final, per iteration; YOLOv5's ModelEMA (decay ramped as
d * (1 - exp(-updates / 2000))); optional AMP. Checkpoints hold tensors and plain values only, so
they load with torch.load(weights_only=True).
"""
from __future__ import annotations

import copy
import csv
import math
import time
from pathlib import Path

import torch
from torch import nn


def param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (decay if p.ndim > 1 else no_decay).append(p)      # BN weights and all biases are 1-D
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def optimizer(model: nn.Module, cfg: dict, lr: float) -> torch.optim.Optimizer:
    if cfg["optimizer"] != "sgd":
        raise ValueError(f"optimizer {cfg['optimizer']}: only sgd is in the recipe")
    return torch.optim.SGD(param_groups(model, cfg["weight_decay"]), lr=lr, momentum=cfg["momentum"],
                           nesterov=cfg["nesterov"])


class Schedule:
    """Per-iteration learning rate: linear warm-up from 0, then cosine from lr to lr_final."""

    def __init__(self, opt: torch.optim.Optimizer, cfg: dict, lr: float, epochs: int, steps_per_epoch: int) -> None:
        self.opt, self.lr, self.final = opt, lr, cfg["lr_final"]
        self.warmup = int(cfg.get("warmup_epochs", 0) * steps_per_epoch)
        self.total = max(1, epochs * steps_per_epoch)
        self.step_count = 0
        self.apply()

    def value(self, step: int) -> float:
        if step < self.warmup:
            return self.lr * (step + 1) / self.warmup
        t = (step - self.warmup) / max(1, self.total - self.warmup)
        return self.final + (self.lr - self.final) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))

    def apply(self) -> None:
        for g in self.opt.param_groups:
            g["lr"] = self.value(self.step_count)

    def step(self) -> None:
        self.step_count += 1
        self.apply()


class EMA:
    """YOLOv5 ModelEMA: an exponential moving average of the weights and buffers."""

    def __init__(self, model: nn.Module, decay: float, updates: int = 0) -> None:
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay_max, self.updates = decay, updates

    def decay(self) -> float:
        return self.decay_max * (1 - math.exp(-self.updates / 2000))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self.decay()
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)


def train_epoch(model: nn.Module, loader, loss_fn, head, opt, sched: Schedule, ema: EMA | None, amp: bool,
                device: str, log_every: int = 50, set_train: bool = True,
                scaler: "torch.amp.GradScaler | None" = None) -> dict:
    """set_train=False for PT2E QAT graphs: they are created in training form and must not be toggled
    (moving one back to train would also undo the BN freeze; evaluate a moved copy instead)."""
    if set_train:
        model.train()
    use_amp = amp and device.startswith("cuda")
    # The caller should keep one scaler for the whole run: a new one starts at a huge scale and skips
    # the first steps until it has calibrated
    scaler = scaler or torch.amp.GradScaler("cuda", enabled=use_amp)
    totals: dict[str, float] = {}
    n = 0
    started = time.time()
    for i, (images, targets) in enumerate(loader):
        x = images.to(device, non_blocking=True).float()
        with torch.autocast("cuda", enabled=use_amp):
            outputs = model(x)
        loss, parts = loss_fn(outputs, targets, head)        # float32 inside
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if ema is not None:
            ema.update(model)
        n += 1
        for k, v in {"loss": loss.item(), **parts}.items():
            totals[k] = totals.get(k, 0.0) + v
        if log_every and i % log_every == 0:
            print(f"  it {i}/{len(loader)} loss {loss.item():.4f} lr {opt.param_groups[0]['lr']:.2e}", flush=True)
    stats = {k: v / max(n, 1) for k, v in totals.items()}
    stats["seconds"] = round(time.time() - started, 1)
    return stats


@torch.no_grad()
def eval_loss(model: nn.Module, loader, loss_fn, head, device: str) -> float:
    model.eval()
    total, n = 0.0, 0
    for images, targets in loader:
        loss, _ = loss_fn(model(images.to(device).float()), targets, head)
        total += loss.item()
        n += 1
    return total / max(n, 1)


class CsvLog:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.fields: list[str] | None = None

    def write(self, row: dict) -> None:
        new = not self.path.exists()
        if self.fields is None:
            self.fields = list(row)
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.fields, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})


def save(path: Path, **state) -> None:
    tmp = Path(str(path) + ".part")
    torch.save(state, tmp)
    tmp.replace(path)


def load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)
