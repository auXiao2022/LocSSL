"""RIO10 dataset wrapper around :class:`CanonicalPoseDataset`."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from .canonical import CanonicalPoseDataset

RIO10_SCENE_NAMES = tuple(f"scene{i:02d}" for i in range(1, 11))


def get_rio10_dataset(
    root: str | Path,
    scene: str,
    split: str = "train",
    transform: Callable | None = None,
    return_pose_matrix: bool = False,
) -> CanonicalPoseDataset:
    if scene not in RIO10_SCENE_NAMES:
        raise ValueError(f"unknown RIO10 scene: {scene}; valid: {RIO10_SCENE_NAMES}")
    return CanonicalPoseDataset(
        scene_root=Path(root) / scene,
        split=split,
        transform=transform,
        return_pose_matrix=return_pose_matrix,
    )
