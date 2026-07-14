"""Learning-rate scheduler factory, driven by `training.scheduler.*` in the config.

Supports the four scheduler types used across the project's configs:
- reduce_on_plateau: for the LSTM baselines (config-driven `factor`/`patience`).
- cosine: for transformer-family fine-tuning, with a linear warmup phase.
- step: fixed-interval decay.
- none: constant learning rate.

`step_scheduler` distinguishes plateau schedulers (which need a metric each
epoch) from step-based ones (which are advanced every optimizer step or
every epoch depending on `interval`), so `trainer.py` can call it uniformly.
"""
from __future__ import annotations

import math
from typing import Optional

import torch


class WarmupCosineScheduler(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int, min_lr: float = 1e-6, last_epoch: int = -1):
        self.warmup_steps = max(warmup_steps, 1)
        self.total_steps = max(total_steps, self.warmup_steps + 1)
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = self.last_epoch + 1
        if step < self.warmup_steps:
            scale = step / self.warmup_steps
            return [base_lr * scale for base_lr in self.base_lrs]
        progress = (step - self.warmup_steps) / max(self.total_steps - self.warmup_steps, 1)
        progress = min(progress, 1.0)
        cosine_scale = 0.5 * (1 + math.cos(math.pi * progress))
        return [self.min_lr + (base_lr - self.min_lr) * cosine_scale for base_lr in self.base_lrs]


def build_scheduler(optimizer: torch.optim.Optimizer, scheduler_cfg, steps_per_epoch: int, num_epochs: int):
    """Returns (scheduler, interval) where interval is "step" or "epoch"; None
    scheduler means constant LR (`scheduler_cfg.type == "none"` or unset)."""
    if scheduler_cfg is None:
        return None, "epoch"

    sched_type = scheduler_cfg.get("type", "none")

    if sched_type == "none":
        return None, "epoch"

    if sched_type == "reduce_on_plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=scheduler_cfg.get("factor", 0.5),
            patience=scheduler_cfg.get("patience", 2),
            min_lr=scheduler_cfg.get("min_lr", 1e-6),
        )
        return scheduler, "epoch_metric"

    if sched_type == "cosine":
        total_steps = steps_per_epoch * num_epochs
        scheduler = WarmupCosineScheduler(
            optimizer,
            warmup_steps=scheduler_cfg.get("warmup_steps", 0),
            total_steps=total_steps,
            min_lr=scheduler_cfg.get("min_lr", 1e-6),
        )
        return scheduler, "step"

    if sched_type == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=scheduler_cfg.get("step_size", 10),
            gamma=scheduler_cfg.get("gamma", 0.1),
        )
        return scheduler, "epoch"

    raise ValueError(f"Unsupported scheduler type '{sched_type}'")


def step_scheduler(scheduler, interval: str, metric_value: Optional[float] = None) -> None:
    if scheduler is None:
        return
    if interval == "epoch_metric":
        scheduler.step(metric_value)
    else:
        scheduler.step()
