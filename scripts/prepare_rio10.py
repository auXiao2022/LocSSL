"""Convert the original RIO10 layout into the LocSSL canonical layout.

Original layout (after unzipping seq01.zip ... seq10.zip and downloading
``intrinsics.txt`` from the official RIO10 GitHub repository):

    rio10_raw/
    ├── intrinsics.txt
    ├── seq01/
    │   ├── seq01_01/
    │   │   ├── frame-000000.color.jpg
    │   │   ├── frame-000000.pose.txt
    │   │   ├── frame-000000.rendered.depth.png
    │   │   └── ...
    │   ├── seq01_02/
    │   │   └── (same structure -- validation, has GT pose)
    │   ├── seq01_03/
    │   │   └── (hidden test, no pose available)
    │   └── ...
    ├── seq02/...
    └── seq10/...

Per the official RIO10 docs (https://github.com/WaldJohannaU/RIO10), the
*_01 sub-sequence is the train reference, *_02 is the validation rescan
with ground-truth poses, and *_03+ are hidden-test rescans with no public
poses. We therefore include *_01 in the canonical ``train`` split and
*_02 in the canonical ``test`` split.

The canonical output is:

    rio10/
    └── scene<NN>/
        ├── rgb/<stem>.jpg
        ├── poses.npz
        ├── intrinsics.json
        ├── splits/{train,test}.txt
        └── README.md

Usage::

    python scripts/prepare_rio10.py \\
        --raw-root datasets/rio10_raw \\
        --output-root datasets/rio10
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np


def _read_pose(path: Path) -> np.ndarray:
    arr = np.loadtxt(path)
    if arr.shape != (4, 4):
        raise ValueError(f"expected 4x4 pose in {path}, got {arr.shape}")
    return arr.astype(np.float64)


def _load_intrinsics(path: Path) -> dict[str, dict]:
    """Parse the official ``intrinsics.txt`` from the RIO10 repository.

    Each non-empty / non-comment line is expected to read
    ``<scene_id> fx fy cx cy [width height]``. The scene id is the integer
    1..10 or zero-padded ``01..10``.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"missing RIO10 intrinsics.txt: {path}. Download it from "
            "https://github.com/WaldJohannaU/RIO10/blob/master/data/intrinsics.txt"
        )
    out: dict[str, dict] = {}
    with open(path) as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.replace(",", " ").split()
            try:
                scene = int(parts[0])
                fx, fy, cx, cy = (float(x) for x in parts[1:5])
                width = int(parts[5]) if len(parts) > 5 else 540
                height = int(parts[6]) if len(parts) > 6 else 960
            except (ValueError, IndexError) as e:
                raise ValueError(f"unparsable intrinsics line: {raw!r}") from e
            key = f"scene{scene:02d}"
            out[key] = {
                "model": "PINHOLE",
                "fx": fx,
                "fy": fy,
                "cx": cx,
                "cy": cy,
                "width": width,
                "height": height,
            }
    return out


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


def _process_scene(
    scene_raw_dir: Path,
    out_dir: Path,
    intrinsics: dict | None,
    link_mode: str,
) -> dict:
    rgb_out = out_dir / "rgb"
    rgb_out.mkdir(parents=True, exist_ok=True)
    splits_out = out_dir / "splits"
    splits_out.mkdir(parents=True, exist_ok=True)

    poses: dict[str, np.ndarray] = {}
    splits: dict[str, list[str]] = {"train": [], "test": []}

    sub_dirs = sorted(d for d in scene_raw_dir.iterdir() if d.is_dir())
    if not sub_dirs:
        raise FileNotFoundError(f"no sub-sequences in {scene_raw_dir}")

    for sub in sub_dirs:
        m = re.match(r"seq(\d+)_(\d+)$", sub.name)
        if not m:
            print(f"  [skip] unrecognized sub-sequence: {sub.name}")
            continue
        scan_id = int(m.group(2))
        if scan_id == 1:
            split = "train"
        elif scan_id == 2:
            split = "test"
        else:
            # Hidden test rescans (no GT pose). We skip them; the official
            # evaluation server is required to score these.
            continue
        color_files = sorted(sub.glob("frame-*.color.jpg"))
        for color in color_files:
            frame = color.stem.replace(".color", "")
            stem = f"{sub.name}__{frame}"
            pose_path = sub / f"{frame}.pose.txt"
            if not pose_path.exists():
                # Some early RIO10 builds shipped without the *.pose.txt for
                # certain frames. We skip silently in that case.
                continue
            try:
                poses[stem] = _read_pose(pose_path)
            except Exception as e:
                print(f"  [skip] {pose_path}: {e}")
                continue
            _materialize(color, rgb_out / f"{stem}.jpg", link_mode)
            splits[split].append(stem)

    np.savez(out_dir / "poses.npz", **poses)
    for split_name, stems in splits.items():
        with open(splits_out / f"{split_name}.txt", "w") as f:
            f.write("\n".join(stems) + "\n")

    if intrinsics is not None:
        with open(out_dir / "intrinsics.json", "w") as f:
            json.dump(intrinsics, f, indent=2)

    readme = (
        f"# RIO10 / {scene_raw_dir.name}\n\n"
        "Canonical LocSSL layout produced by `scripts/prepare_rio10.py`.\n"
        f"- Frames with GT pose: {len(poses)}\n"
        f"- Train (*_01 reference scan): {len(splits['train'])}\n"
        f"- Test  (*_02 rescan with GT): {len(splits['test'])}\n"
        "- Hidden-test rescans (*_03+) are intentionally not included; use\n"
        "  the official RIO10 evaluation server to score those.\n"
        "- License: research-only, registration required.\n"
        "- Source: https://waldjohannau.github.io/RIO10/\n"
    )
    (out_dir / "README.md").write_text(readme)

    return {
        "scene": scene_raw_dir.name,
        "n_frames": len(poses),
        "n_train": len(splits["train"]),
        "n_test": len(splits["test"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare RIO10 for LocSSL.")
    parser.add_argument(
        "--raw-root", required=True, help="Directory containing seqNN/ folders + intrinsics.txt."
    )
    parser.add_argument(
        "--output-root", required=True, help="Destination directory for the canonical layout."
    )
    parser.add_argument(
        "--intrinsics-txt",
        default=None,
        help="Override path to RIO10 intrinsics.txt; defaults to <raw_root>/intrinsics.txt.",
    )
    parser.add_argument(
        "--link-mode",
        choices=("symlink", "hardlink", "copy"),
        default="symlink",
    )
    parser.add_argument("--scenes", nargs="*", default=None, help="Subset like scene01 scene02.")
    args = parser.parse_args()

    raw_root = Path(args.raw_root).resolve()
    out_root = Path(args.output_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    intrinsics_path = Path(args.intrinsics_txt or raw_root / "intrinsics.txt")
    try:
        all_intrinsics = _load_intrinsics(intrinsics_path)
    except FileNotFoundError as e:
        print(f"[warning] {e}\n         falling back to scene-level intrinsics.json absent.")
        all_intrinsics = {}

    scene_dirs = sorted(
        d for d in raw_root.iterdir() if d.is_dir() and re.match(r"seq\d+$", d.name)
    )
    if args.scenes:
        wanted = set(args.scenes)
        scene_dirs = [d for d in scene_dirs if f"scene{int(d.name[3:]):02d}" in wanted]
    if not scene_dirs:
        raise FileNotFoundError(f"no seqNN/ folders under {raw_root}")

    summaries: list[dict] = []
    for scene_dir in scene_dirs:
        scene_idx = int(scene_dir.name[3:])
        canonical_name = f"scene{scene_idx:02d}"
        out_scene = out_root / canonical_name
        out_scene.mkdir(parents=True, exist_ok=True)
        print(f"[RIO10] preparing {scene_dir.name} -> {canonical_name} ...", flush=True)
        info = _process_scene(
            scene_dir,
            out_scene,
            intrinsics=all_intrinsics.get(canonical_name),
            link_mode=args.link_mode,
        )
        info["scene"] = canonical_name
        summaries.append(info)
        print(f"        train={info['n_train']} test={info['n_test']} total={info['n_frames']}")

    with open(out_root / "summary.json", "w") as f:
        json.dump(summaries, f, indent=2)
    print(f"\nDone. Wrote {out_root}/summary.json")


if __name__ == "__main__":
    main()
