"""Stage unlabeled images from prepared datasets into ``__pretrain_corpus__``.

After running the three ``prepare_*.py`` scripts, run this script to
populate the ``__pretrain_corpus__`` directories referenced by
``configs/pretrain/locssl_vits16.yaml``. Each entry is a symlink (or
hardlink / copy) of the *training-split* images so the unlabeled
pretraining corpus is exactly the union of the three datasets' training
images (no pose information is consumed).

Usage::

    python scripts/build_pretrain_corpus.py \\
        --datasets-root datasets/ \\
        --link-mode symlink
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

_IMG_EXT = {".png", ".jpg", ".jpeg"}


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
        raise ValueError(mode)


def _stage_dataset(dataset_root: Path, link_mode: str) -> int:
    """Iterate over every scene/sequence under ``dataset_root``, read its
    ``splits/train.txt``, and stage every training image under
    ``dataset_root/__pretrain_corpus__/<scene>__<stem>.<ext>``.
    """
    if not dataset_root.exists():
        print(f"[skip] {dataset_root} does not exist.")
        return 0
    out_dir = dataset_root / "__pretrain_corpus__"
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for scene_dir in sorted(dataset_root.iterdir()):
        if not scene_dir.is_dir() or scene_dir.name == "__pretrain_corpus__":
            continue
        train_split = scene_dir / "splits" / "train.txt"
        rgb_dir = scene_dir / "rgb"
        if not train_split.exists() or not rgb_dir.exists():
            continue
        with open(train_split) as f:
            stems = [s.strip() for s in f if s.strip()]
        for stem in stems:
            for ext in _IMG_EXT:
                src = rgb_dir / f"{stem}{ext}"
                if src.exists():
                    dst = out_dir / f"{scene_dir.name}__{stem}{ext}"
                    _materialize(src, dst, link_mode)
                    count += 1
                    break
    print(f"  staged {count} images under {out_dir}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the LocSSL pretraining corpus.")
    parser.add_argument(
        "--datasets-root", required=True, help="Parent of 7scenes/, rio10/, robotcar/."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["7scenes", "rio10", "robotcar"],
        help="Dataset subdirectories to include.",
    )
    parser.add_argument("--link-mode", choices=("symlink", "hardlink", "copy"), default="symlink")
    args = parser.parse_args()

    root = Path(args.datasets_root).resolve()
    total = 0
    for name in args.datasets:
        print(f"[corpus] {name}")
        total += _stage_dataset(root / name, link_mode=args.link_mode)
    print(f"\nDone. Total pretraining images: {total}")


if __name__ == "__main__":
    main()
