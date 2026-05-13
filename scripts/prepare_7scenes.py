"""Convert the original Microsoft 7-Scenes layout into the LocSSL canonical layout.

Original layout (after downloading the seven scene zip files and unpacking):

    7scenes_raw/
    ├── chess/
    │   ├── TrainSplit.txt
    │   ├── TestSplit.txt
    │   ├── seq-01/
    │   │   ├── frame-000000.color.png
    │   │   ├── frame-000000.pose.txt
    │   │   ├── frame-000000.depth.png
    │   │   └── ...
    │   ├── seq-02/
    │   └── ...
    ├── fire/
    ├── heads/
    ├── office/
    ├── pumpkin/
    ├── redkitchen/
    └── stairs/

``Train/TestSplit.txt`` lists sequence indices like ``sequence1``, ``sequence2``
(one per line, possibly with the "sequence" prefix or just a number).

This script converts the above into:

    7scenes/
    └── <scene>/
        ├── rgb/<stem>.png        (symlink to original color image)
        ├── poses.npz              (4x4 camera-to-world matrices keyed by stem)
        ├── intrinsics.json        (Kinect v1 intrinsics, 640x480)
        └── splits/{train,test}.txt   (stems, one per line)

The Kinect intrinsics are constant across scenes:
    fx = fy = 585, cx = 320, cy = 240,  image size 640 x 480.

Usage::

    python scripts/prepare_7scenes.py \\
        --raw-root datasets/7scenes_raw \\
        --output-root datasets/7scenes
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

SCENES = ("chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs")

# Kinect v1 intrinsics shipped with 7-Scenes (used by every published baseline).
KINECT_FX = 585.0
KINECT_FY = 585.0
KINECT_CX = 320.0
KINECT_CY = 240.0
IMAGE_W = 640
IMAGE_H = 480


def _seq_id_from_line(line: str) -> str:
    """Parse a sequence id from a TrainSplit.txt line.

    7-Scenes uses lines like ``sequence1`` / ``sequence2``; we normalise to
    the actual on-disk folder ``seq-01`` / ``seq-02``.
    """
    line = line.strip()
    if not line:
        return ""
    m = re.match(r"(?:sequence)?\s*(\d+)$", line, re.IGNORECASE)
    if not m:
        raise ValueError(f"unparsable split line: {line!r}")
    n = int(m.group(1))
    return f"seq-{n:02d}"


def _read_pose(path: Path) -> np.ndarray:
    """Read a 4x4 pose file shipped with 7-Scenes (whitespace separated)."""
    arr = np.loadtxt(path)
    if arr.shape != (4, 4):
        raise ValueError(f"expected 4x4 pose in {path}, got {arr.shape}")
    return arr.astype(np.float64)


def _process_scene(scene_dir: Path, out_dir: Path, link_mode: str) -> dict:
    train_seqs = _load_split(scene_dir / "TrainSplit.txt")
    test_seqs = _load_split(scene_dir / "TestSplit.txt")

    rgb_out = out_dir / "rgb"
    rgb_out.mkdir(parents=True, exist_ok=True)
    splits_out = out_dir / "splits"
    splits_out.mkdir(parents=True, exist_ok=True)

    poses: dict[str, np.ndarray] = {}
    splits: dict[str, list[str]] = {"train": [], "test": []}
    for split_name, seqs in (("train", train_seqs), ("test", test_seqs)):
        for seq_id in seqs:
            seq_path = scene_dir / seq_id
            if not seq_path.exists():
                raise FileNotFoundError(f"missing sequence dir: {seq_path}")
            color_files = sorted(seq_path.glob("frame-*.color.png"))
            if not color_files:
                raise FileNotFoundError(f"no color frames in {seq_path}")
            for color in color_files:
                # Stem = "seq-01__frame-000000" to avoid cross-sequence collisions.
                frame = color.stem.replace(".color", "")
                stem = f"{seq_id}__{frame}"
                pose_path = seq_path / f"{frame}.pose.txt"
                if not pose_path.exists():
                    raise FileNotFoundError(f"missing pose: {pose_path}")
                poses[stem] = _read_pose(pose_path)
                _materialize(color, rgb_out / f"{stem}.png", link_mode)
                splits[split_name].append(stem)

    np.savez(out_dir / "poses.npz", **poses)
    for split_name, stems in splits.items():
        with open(splits_out / f"{split_name}.txt", "w") as f:
            f.write("\n".join(stems) + "\n")

    intrinsics = {
        "model": "PINHOLE",
        "width": IMAGE_W,
        "height": IMAGE_H,
        "fx": KINECT_FX,
        "fy": KINECT_FY,
        "cx": KINECT_CX,
        "cy": KINECT_CY,
        "source": "Kinect v1 (Microsoft 7-Scenes)",
    }
    with open(out_dir / "intrinsics.json", "w") as f:
        json.dump(intrinsics, f, indent=2)

    # A short per-scene README so the dataset directory is self-documenting.
    readme = (
        f"# 7-Scenes / {scene_dir.name}\n\n"
        "Canonical LocSSL layout produced by `scripts/prepare_7scenes.py`.\n"
        f"- Frames: {len(poses)}\n"
        f"- Train stems: {len(splits['train'])}\n"
        f"- Test stems:  {len(splits['test'])}\n"
        f"- Intrinsics: fx=fy={KINECT_FX}, cx={KINECT_CX}, cy={KINECT_CY}, size={IMAGE_W}x{IMAGE_H}.\n"
        "- License: Microsoft Research License (research only).\n"
        "- Source: https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/\n"
    )
    (out_dir / "README.md").write_text(readme)

    return {
        "scene": scene_dir.name,
        "n_frames": len(poses),
        "n_train": len(splits["train"]),
        "n_test": len(splits["test"]),
    }


def _materialize(src: Path, dst: Path, mode: str) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    src = src.resolve()
    if mode == "symlink":
        os.symlink(src, dst)
    elif mode == "hardlink":
        os.link(src, dst)
    elif mode == "copy":
        import shutil

        shutil.copy2(src, dst)
    else:
        raise ValueError(f"unknown link mode: {mode}")


def _load_split(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"missing split file: {path}")
    out: list[str] = []
    with open(path) as f:
        for line in f:
            seq = _seq_id_from_line(line)
            if seq:
                out.append(seq)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 7-Scenes for LocSSL.")
    parser.add_argument(
        "--raw-root", required=True, help="Directory containing the seven scene folders."
    )
    parser.add_argument(
        "--output-root", required=True, help="Destination directory for the canonical layout."
    )
    parser.add_argument(
        "--link-mode",
        choices=("symlink", "hardlink", "copy"),
        default="symlink",
        help="How to materialize images in the canonical rgb/ folder.",
    )
    parser.add_argument(
        "--scenes", nargs="*", default=list(SCENES), help="Subset of scenes to process."
    )
    args = parser.parse_args()

    raw_root = Path(args.raw_root).resolve()
    out_root = Path(args.output_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    summaries: list[dict] = []
    for scene in args.scenes:
        if scene not in SCENES:
            raise ValueError(f"unknown 7-Scenes scene: {scene}; valid: {SCENES}")
        scene_dir = raw_root / scene
        if not scene_dir.exists():
            raise FileNotFoundError(f"scene not found: {scene_dir}")
        out_scene = out_root / scene
        out_scene.mkdir(parents=True, exist_ok=True)
        print(f"[7-Scenes] preparing {scene} ...", flush=True)
        info = _process_scene(scene_dir, out_scene, link_mode=args.link_mode)
        summaries.append(info)
        print(f"           train={info['n_train']} test={info['n_test']} total={info['n_frames']}")

    with open(out_root / "summary.json", "w") as f:
        json.dump(summaries, f, indent=2)
    print(f"\nDone. Wrote {out_root}/summary.json")


if __name__ == "__main__":
    main()
