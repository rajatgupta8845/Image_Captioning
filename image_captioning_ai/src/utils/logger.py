"""Lightweight experiment logger: CSV metrics history + optional TensorBoard."""
from __future__ import annotations

import csv
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional


def get_console_logger(name: str, log_dir: Optional[str] = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s] %(name)s - %(levelname)s - %(message)s", "%H:%M:%S")

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    if log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(Path(log_dir) / "train.log", encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
    return logger


class ExperimentLogger:
    """Records per-epoch metrics to a CSV file and (optionally) TensorBoard.

    Kept dependency-light: TensorBoard is used only if `torch.utils.tensorboard`
    is importable and `use_tensorboard=True`; otherwise CSV + console logging
    are always available.
    """

    def __init__(self, log_dir: str, experiment_name: str, use_tensorboard: bool = True):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_name = experiment_name
        self.console = get_console_logger(experiment_name, str(self.log_dir))
        self.csv_path = self.log_dir / "metrics.csv"
        self._csv_fields: Optional[list] = None
        self.writer = None
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(log_dir=str(self.log_dir / "tensorboard"))
            except ImportError:
                self.console.warning("tensorboard not installed; skipping TB logging")

    def log_metrics(self, metrics: Dict[str, Any], step: int) -> None:
        row = {"step": step, **metrics}
        write_header = self._csv_fields is None
        if write_header:
            self._csv_fields = list(row.keys())
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self._csv_fields)
            if write_header:
                writer.writeheader()
            writer.writerow(row)

        readable = " | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items())
        self.console.info(f"step={step} | {readable}")

        if self.writer is not None:
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    self.writer.add_scalar(key, value, step)

    def log_samples(self, samples: list, epoch: int) -> None:
        """Persist generated captions for qualitative tracking across epochs."""
        path = self.log_dir / f"samples_epoch_{epoch}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(samples, f, indent=2, ensure_ascii=False)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
