"""Checkpoint save/load + best-model tracking.

Checkpoints bundle everything needed to resume training exactly (model,
optimizer, scheduler, epoch, running best-metric value) plus the resolved
config, so a checkpoint directory is self-describing -- you can hand someone
just the `.pt` file and they can reload the right architecture without
separately tracking which YAML produced it.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch


def save_checkpoint(
    checkpoint_dir: str,
    epoch: int,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler,
    metric_value: float,
    metric_name: str,
    config: Dict[str, Any],
    is_best: bool,
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "metric_value": metric_value,
        "metric_name": metric_name,
        "config": dict(config),
        "extra": extra or {},
    }

    last_path = os.path.join(checkpoint_dir, "last.pt")
    torch.save(state, last_path)

    if is_best:
        best_path = os.path.join(checkpoint_dir, "best.pt")
        torch.save(state, best_path)

    epoch_path = os.path.join(checkpoint_dir, f"epoch_{epoch:03d}.pt")
    return best_path if is_best else last_path


def load_checkpoint(path: str, model: torch.nn.Module, optimizer=None, scheduler=None, map_location: str = "cpu") -> Dict[str, Any]:
    state = torch.load(path, map_location=map_location)
    model.load_state_dict(state["model_state_dict"])
    if optimizer is not None and state.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(state["optimizer_state_dict"])
    if scheduler is not None and state.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(state["scheduler_state_dict"])
    return state


class BestMetricTracker:
    """Tracks whether the latest epoch improved on the monitored metric,
    respecting the metric's natural direction (loss: lower is better, CIDEr/
    BLEU/etc.: higher is better)."""

    _HIGHER_IS_BETTER_PREFIXES = ("val_cider", "val_bleu", "val_meteor", "val_rouge", "val_spice")

    def __init__(self, metric_name: str):
        self.metric_name = metric_name
        self.higher_is_better = metric_name.startswith(self._HIGHER_IS_BETTER_PREFIXES)
        self.best_value: Optional[float] = None

    def update(self, value: float) -> bool:
        if self.best_value is None:
            self.best_value = value
            return True
        improved = value > self.best_value if self.higher_is_better else value < self.best_value
        if improved:
            self.best_value = value
        return improved
