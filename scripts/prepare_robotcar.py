"""Convert Oxford RobotCar traversals into the LocSSL canonical layout.

The raw Oxford RobotCar dataset ships:

- ``stereo/centre/<timestamp>.png``   Bayer-encoded centre-camera frames.
- ``stereo/centre.timestamps``        per-image timestamps (in microseconds).
- ``stereo.txt``                      stereo intrinsics file.
- ``gps/ins.csv``                     INS / GPS recordings.
- ``vo/vo.csv``                       visual odometry estimates.

The official Oxford RobotCar SDK provides scripts to:

1. Bayer-debayer + undistort the centre-camera images
   (``python image.py <bayer.png> models/``).
2. Interpolate per-image 4x4 SE(3) poses by pose-interpolating the INS or VO
   stream at the image timestamps (``interpolate_poses.py``).

This LocSSL preparation script assumes you have already run the SDK
pre-processing once per traversal and produced, for each traversal:

    robotcar_raw/<traversal>/
    ├── images/<timestamp>.png      undistorted RGB
    └── poses.csv                    columns: timestamp,x,y,z,qw,qx,qy,qz
                                     (camera-to-world, world = first frame)

You can produce these two files with the helper at the bottom of this
docstring (see ``--example-sdk-recipe``). LocSSL itself does not depend on
the SDK at runtime.

The script writes:

    robotcar/<traversal>/
    ├── rgb/<timestamp>.png
    ├── poses.npz
    ├── intrinsics.json
    ├── splits/{train,test}.txt
    └── README.md

The train/test split follows the AtLoc protocol: every 5th frame goes to
``test`` and the rest to ``train`` (configurable via ``--test-stride``).

Usage::

    python scripts/prepare_robotcar.py \\
        --raw-root datasets/robotcar_raw \\
        --output-root datasets/robotcar \\
        --traversals overcast_reference sun rain night
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np


# Defaults for the centre stereo camera after the official SDK undistortion.
# The actual numbers depend on the camera model file; we expose them as CLI
# arguments so users can override on a per-run basis.
DEFAULT_FX = 964.828979
DEFAULT_FY = 964.828979
DEFAULT_CX = 643.788025
DEFAULT_CY = 484.407990
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 960


def _quat_to_matrix(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    n = (qw * qw + qx * qx + qy * qy + qz * qz) ** 0.5
    if n == 0:
        raise ValueError("zero-norm quaternion")
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    R = np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )
    return R


def _load_poses_csv(path: Path) -> dict[str, np.ndarray]:
    """Read the helper-format poses CSV: ``timestamp,x,y,z,qw,qx,qy,qz``."""
    poses: dict[str, np.ndarray] = {}
    with open(path) as f:
        reader = csv.reader(f)
        header = next(reader)
        expected = ["timestamp", "x", "y", "z", "qw", "qx", "qy", "qz"]
        if [h.strip().lower() for h in header] != expected:
            raise ValueError(
                f"unexpected poses.csv header in {path}: got {header}, expected {expected}"
            )
        for row in reader:
            if not row:
                continue
            ts = str(row[0]).strip()
            x, y, z = (float(row[i]) for i in (1, 2, 3))
            qw, qx, qy, qz = (float(row[i]) for i in (4, 5, 6, 7))
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = _quat_to_matrix(qw, qx, qy, qz)
            T[:3, 3] = (x, y, z)
            poses[ts] = T
    return poses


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


def _process_traversal(
    traversal_dir: Path,
    out_dir: Path,
    link_mode: str,
    test_stride: int,
    intrinsics: dict,
) -> dict:
    rgb_src = traversal_dir / "images"
    if not rgb_src.exists():
        raise FileNotFoundError(
            f"missing undistorted images dir: {rgb_src}. See the docstring of this "
            "script for the expected `images/` + `poses.csv` SDK output."
        )
    poses_csv = traversal_dir / "poses.csv"
    if not poses_csv.exists():
        raise FileNotFoundError(f"missing poses.csv: {poses_csv}")
    poses = _load_poses_csv(poses_csv)

    rgb_out = out_dir / "rgb"
    rgb_out.mkdir(parents=True, exist_ok=True)
    splits_out = out_dir / "splits"
    splits_out.mkdir(parents=True, exist_ok=True)

    timestamps = sorted(p.stem for p in rgb_src.glob("*.png"))
    kept_poses: dict[str, np.ndarray] = {}
    train_stems: list[str] = []
    test_stems: list[str] = []
    for i, ts in enumerate(timestamps):
        if ts not in poses:
            continue
        kept_poses[ts] = poses[ts]
        _materialize(rgb_src / f"{ts}.png", rgb_out / f"{ts}.png", link_mode)
        if test_stride > 0 and i % test_stride == 0:
            test_stems.append(ts)
        else:
            train_stems.append(ts)

    np.savez(out_dir / "poses.npz", **kept_poses)
    for split_name, stems in (("train", train_stems), ("test", test_stems)):
        with open(splits_out / f"{split_name}.txt", "w") as f:
            f.write("\n".join(stems) + "\n")

    with open(out_dir / "intrinsics.json", "w") as f:
        json.dump(intrinsics, f, indent=2)

    readme = (
        f"# Oxford RobotCar / {traversal_dir.name}\n\n"
        "Canonical LocSSL layout produced by `scripts/prepare_robotcar.py`.\n"
        f"- Frames with INS-interpolated pose: {len(kept_poses)}\n"
        f"- Train: {len(train_stems)}\n"
        f"- Test:  {len(test_stems)} (every {test_stride}th frame, AtLoc-style)\n"
        "- Intrinsics: see intrinsics.json (defaults match the SDK undistorted centre camera).\n"
        "- License: CC BY-NC-SA 4.0.\n"
        "- Source: https://robotcar-dataset.robots.ox.ac.uk/\n"
    )
    (out_dir / "README.md").write_text(readme)

    return {
        "traversal": traversal_dir.name,
        "n_frames": len(kept_poses),
        "n_train": len(train_stems),
        "n_test": len(test_stems),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Oxford RobotCar for LocSSL.")
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument(
        "--traversals",
        nargs="+",
        required=True,
        help="Subdirectories under raw-root, e.g. overcast_reference sun rain night.",
    )
    parser.add_argument("--link-mode", choices=("symlink", "hardlink", "copy"), default="symlink")
    parser.add_argument("--test-stride", type=int, default=5, help="Every Nth frame goes to test.")
    parser.add_argument("--fx", type=float, default=DEFAULT_FX)
    parser.add_argument("--fy", type=float, default=DEFAULT_FY)
    parser.add_argument("--cx", type=float, default=DEFAULT_CX)
    parser.add_argument("--cy", type=float, default=DEFAULT_CY)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    args = parser.parse_args()

    raw_root = Path(args.raw_root).resolve()
    out_root = Path(args.output_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    intrinsics = {
        "model": "PINHOLE",
        "fx": args.fx,
        "fy": args.fy,
        "cx": args.cx,
        "cy": args.cy,
        "width": args.width,
        "height": args.height,
        "source": "Oxford RobotCar SDK undistorted centre camera",
    }

    summaries: list[dict] = []
    for traversal in args.traversals:
        t_dir = raw_root / traversal
        if not t_dir.exists():
            raise FileNotFoundError(f"missing traversal: {t_dir}")
        out_t = out_root / traversal
        out_t.mkdir(parents=True, exist_ok=True)
        print(f"[RobotCar] preparing {traversal} ...", flush=True)
        info = _process_traversal(t_dir, out_t, args.link_mode, args.test_stride, intrinsics)
        summaries.append(info)
        print(
            f"           train={info['n_train']} test={info['n_test']} total={info['n_frames']}"
        )

    with open(out_root / "summary.json", "w") as f:
        json.dump(summaries, f, indent=2)
    print(f"\nDone. Wrote {out_root}/summary.json")


if __name__ == "__main__":
    main()
