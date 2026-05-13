"""Canonical pose-regression dataset format used by all three benchmarks.

After running the dataset preparation scripts, every scene/sequence
directory contains:

- ``rgb/``                undistorted RGB frames (``*.png`` or ``*.jpg``)
- ``poses.npz``           per-frame 4×4 camera-to-world matrices, keyed by image stem
- ``intrinsics.json``     camera intrinsics (per-scene or per-frame)
- ``splits/{train,val,test}.txt``   one image stem per line

This module defines :class:`CanonicalPoseDataset`, a single
``torch.utils.data.Dataset`` that all three benchmarks (RIO10, Oxford
RobotCar, 7-Scenes) reuse via thin wrappers in :mod:`locssl.data`.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def _matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
    """Convert a (3, 3) rotation matrix to a unit quaternion (w, x, y, z)."""
    if R.shape != (3, 3):
        raise ValueError(f"expected (3,3), got {R.shape}")
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = 0.5 / np.sqrt(tr + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q = q / (np.linalg.norm(q) + 1e-12)
    return q.astype(np.float32)


@dataclass
class CanonicalSample:
    image_path: Path
    translation: np.ndarray  # (3,)
    quaternion: np.ndarray  # (4,) wxyz
    pose: np.ndarray  # (4, 4)
    stem: str


class CanonicalPoseDataset(Dataset):
    """Dataset over the canonical scene layout described above.

    Args:
        scene_root: Path to the scene directory (containing rgb/, poses.npz,
            intrinsics.json and splits/*.txt).
        split: One of ``"train"``, ``"val"``, ``"test"``.
        transform: Optional callable applied to the loaded PIL image.
        return_pose_matrix: If True, also include the 4×4 pose matrix in the
            returned sample (useful for evaluation).
    """

    def __init__(
        self,
        scene_root: str | Path,
        split: str = "train",
        transform: Callable | None = None,
        return_pose_matrix: bool = False,
    ):
        self.root = Path(scene_root)
        if split not in {"train", "val", "test"}:
            raise ValueError(f"split must be train|val|test, got {split}")
        self.split = split
        self.transform = transform
        self.return_pose_matrix = return_pose_matrix

        split_file = self.root / "splits" / f"{split}.txt"
        if not split_file.exists():
            raise FileNotFoundError(f"missing split file: {split_file}")
        with open(split_file) as f:
            self.stems = [line.strip() for line in f if line.strip()]

        # Pose source.
        poses = np.load(self.root / "poses.npz")
        self.poses: dict[str, np.ndarray] = {k: poses[k].astype(np.float64) for k in poses.files}

        intrinsics_file = self.root / "intrinsics.json"
        with open(intrinsics_file) as f:
            self.intrinsics = json.load(f)

        self.rgb_dir = self.root / "rgb"
        # Resolve image extensions once.
        self.image_paths: list[Path] = []
        for stem in self.stems:
            for ext in (".png", ".jpg", ".jpeg"):
                p = self.rgb_dir / f"{stem}{ext}"
                if p.exists():
                    self.image_paths.append(p)
                    break
            else:
                raise FileNotFoundError(f"no image found for stem {stem} under {self.rgb_dir}")

    def __len__(self) -> int:
        return len(self.stems)

    def _build_sample(self, idx: int) -> CanonicalSample:
        stem = self.stems[idx]
        path = self.image_paths[idx]
        if stem not in self.poses:
            raise KeyError(f"pose missing for {stem}")
        pose = self.poses[stem]
        if pose.shape != (4, 4):
            raise ValueError(f"pose for {stem} has shape {pose.shape}")
        t = pose[:3, 3].astype(np.float32)
        q = _matrix_to_quaternion(pose[:3, :3])
        return CanonicalSample(image_path=path, translation=t, quaternion=q, pose=pose, stem=stem)

    def __getitem__(self, idx: int) -> dict:
        sample = self._build_sample(idx)
        with Image.open(sample.image_path) as im:
            image = im.convert("RGB")
        if self.transform is not None:
            image_t = self.transform(image)
        else:
            image_t = image  # Caller decides what to do with PIL.
        out: dict = {
            "image": image_t,
            "translation": torch.from_numpy(sample.translation),
            "quaternion": torch.from_numpy(sample.quaternion),
            "stem": sample.stem,
        }
        if self.return_pose_matrix:
            out["pose"] = torch.from_numpy(sample.pose.astype(np.float32))
        return out
