"""Lightweight logging helpers for LocSSL training scripts."""

from __future__ import annotations

import logging
import sys
import time
from collections import defaultdict, deque
from collections.abc import Iterable
from pathlib import Path

import torch

from .distributed import is_main_process


def setup_logger(output_dir: str | Path | None = None, name: str = "locssl") -> logging.Logger:
    """Configure a stdout (and optionally file) logger for the main process.

    Non-main ranks get a NullHandler so they stay silent.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    # Reset existing handlers (idempotent under e.g. notebook re-runs).
    for h in list(logger.handlers):
        logger.removeHandler(h)

    if not is_main_process():
        logger.addHandler(logging.NullHandler())
        return logger

    fmt = logging.Formatter(
        fmt="[%(asctime)s][%(levelname)s][%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(output_dir / "log.txt")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


class SmoothedValue:
    """Track a series of values and produce a smoothed (windowed) mean."""

    def __init__(self, window: int = 20):
        self.deque: deque[float] = deque(maxlen=window)
        self.total = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.deque.append(float(value))
        self.total += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        if not self.deque:
            return 0.0
        return sum(self.deque) / len(self.deque)

    @property
    def global_avg(self) -> float:
        if self.count == 0:
            return 0.0
        return self.total / self.count


class MetricTracker:
    """Tracks named scalar metrics with smoothed and global means."""

    def __init__(self, window: int = 20):
        self.window = window
        self.meters: dict[str, SmoothedValue] = defaultdict(
            lambda: SmoothedValue(window=self.window)
        )
        self._t0 = time.time()

    def update(self, **kwargs) -> None:
        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor):
                v = v.detach().float().mean().item()
            self.meters[k].update(v)

    def format(self, keys: Iterable[str] | None = None) -> str:
        keys = list(keys) if keys is not None else list(self.meters.keys())
        parts = [f"{k}={self.meters[k].avg:.4f}" for k in keys]
        elapsed = time.time() - self._t0
        parts.append(f"elapsed={elapsed:.1f}s")
        return " ".join(parts)
