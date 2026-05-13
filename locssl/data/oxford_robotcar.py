"""Oxford RobotCar dataset wrapper around :class:`CanonicalPoseDataset`.

Note that we follow the AtLoc protocol of selecting a subset of traversals
for training and testing. The exact list of traversals used by the LocSSL
manuscript is documented in ``docs/REPRODUCE.md`` and configured via
``configs/finetune/robotcar.yaml``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from .canonical import CanonicalPoseDataset


def get_robotcar_dataset(
    root: str | Path,
    sequence: str,
    split: str = "train",
    transform: Callable | None = None,
    return_pose_matrix: bool = False,
) -> CanonicalPoseDataset:
    """Return a canonical pose-regression dataset for one RobotCar traversal.

    The ``root`` directory is expected to contain one subdirectory per
    selected traversal (e.g. ``overcast``, ``snow``, ``night``), each with
    the canonical pose-regression layout.
    """
    return CanonicalPoseDataset(
        scene_root=Path(root) / sequence,
        split=split,
        transform=transform,
        return_pose_matrix=return_pose_matrix,
    )
