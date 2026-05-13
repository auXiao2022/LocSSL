"""Shared helpers for the engine entry points."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import yaml


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise TypeError(f"config root must be a dict, got {type(cfg)}")
    return cfg


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    parser.add_argument("--output", required=True, help="Output directory for logs/checkpoints.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--device", default="cuda", help="Compute device.")
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of dataloader workers per process.",
    )
    return parser


class CosineWarmupLR:
    """Cosine LR schedule with linear warmup, applied per-step.

    Mirrors common SSL practice (DINOv2 / iBOT). ``base_lr`` is the LR
    after warmup; the LR decays from ``base_lr`` to ``min_lr`` along a
    cosine over the remaining steps.
    """

    def __init__(
        self,
        optimizer,
        base_lr: float,
        warmup_steps: int,
        total_steps: int,
        min_lr: float = 0.0,
    ):
        self.optimizer = optimizer
        self.base_lr = float(base_lr)
        self.warmup_steps = int(max(0, warmup_steps))
        self.total_steps = int(max(1, total_steps))
        self.min_lr = float(min_lr)
        self.last_lr = 0.0

    def get_lr(self, step: int) -> float:
        if step < self.warmup_steps:
            if self.warmup_steps == 0:
                return self.base_lr
            return self.base_lr * (step + 1) / max(1, self.warmup_steps)
        progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (
            1.0 + math.cos(math.pi * progress)
        )

    def step(self, step: int) -> float:
        lr = self.get_lr(step)
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr * pg.get("lr_scale", 1.0)
        self.last_lr = lr
        return lr
