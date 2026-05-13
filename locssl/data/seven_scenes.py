"""7-Scenes dataset wrapper around :class:`CanonicalPoseDataset`.

After running ``scripts/prepare_7scenes.py``, each of the seven scenes
follows the canonical layout:

    datasets/7scenes/<scene>/{rgb/, poses.npz, intrinsics.json, splits/}

This module simply exposes the list of scene names and a factory that
returns a ``CanonicalPoseDataset`` instance.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from .canonical import CanonicalPoseDataset

SEVEN_SCENES_NAMES = (
    "chess",
    "fire",
    "heads",
    "office",
    "pumpkin",
    "redkitchen",
    "stairs",
)


def get_seven_scenes_dataset(
    root: str | Path,
    scene: str,
    split: str = "train",
    transform: Callable | None = None,
    return_pose_matrix: bool = False,
) -> CanonicalPoseDataset:
    if scene not in SEVEN_SCENES_NAMES:
        raise ValueError(f"unknown 7-Scenes scene: {scene}; valid: {SEVEN_SCENES_NAMES}")
    return CanonicalPoseDataset(
        scene_root=Path(root) / scene,
        split=split,
        transform=transform,
        return_pose_matrix=return_pose_matrix,
    )
