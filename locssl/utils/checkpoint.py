"""Checkpoint save/load helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def save_checkpoint(
    state: dict[str, Any], output_dir: str | Path, name: str = "checkpoint.pth"
) -> Path:
    """Save a checkpoint dict atomically.

    A ``*.tmp`` file is written first then renamed to avoid partially
    written checkpoints on crashes.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    final = output_dir / name
    tmp = output_dir / (name + ".tmp")
    torch.save(state, tmp)
    tmp.replace(final)
    return final


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a checkpoint, returning the saved dictionary."""
    return torch.load(path, map_location=map_location, weights_only=False)
