"""Task 6: Stuff/Sky/Undistort mask overlay (CPU).

Per selected frame, save 4 separate PNGs:
  06_mask__{frame}__orig.png
  06_mask__{frame}__stuff.png
  06_mask__{frame}__sky.png
  06_mask__{frame}__undistort.png
"""
from __future__ import annotations

import argparse
import os
import pickle

import numpy as np
from PIL import Image

from .io_utils import ensure_dir


PREFIX = "06_mask"


def _safe_name(name: str) -> str:
    return name.replace("/", "_").replace("\\", "_").rsplit(".", 1)[0]


def _blend(base: np.ndarray, mask: np.ndarray, color, alpha=0.5) -> np.ndarray:
    out = base.astype(np.float32).copy()
    for c in range(3):
        out[..., c] = np.where(mask, (1 - alpha) * out[..., c] + alpha * color[c], out[..., c])
    return out.clip(0, 255).astype(np.uint8)


def _to_bool_np(m):
    if hasattr(m, "numpy"):
        m = m.cpu().numpy() if hasattr(m, "cpu") else m.numpy()
    return np.asarray(m).astype(bool)


def make_plots(masks_pkl: str, out_dir: str, k: int = 5,
               image_root: str | None = None):
    ensure_dir(out_dir)
    masks = pickle.load(open(masks_pkl, "rb"))
    if image_root is None:
        image_root = os.path.dirname(masks_pkl)

    keys = list(masks.keys())
    if k >= len(keys):
        sel = keys
    else:
        idxs = np.linspace(0, len(keys) - 1, k, dtype=int)
        sel = [keys[i] for i in idxs]

    for name in sel:
        img_path = os.path.join(image_root, name)
        if not os.path.exists(img_path):
            print(f"  [skip] image not found: {img_path}")
            continue
        img = np.array(Image.open(img_path).convert("RGB"))
        try:
            stuff_m, sky_m, dist_m = [_to_bool_np(m) for m in masks[name]]
        except Exception as e:
            print(f"  [skip] cannot decode mask for {name}: {e}")
            continue

        H, W = stuff_m.shape
        if img.shape[:2] != (H, W):
            img = np.array(Image.fromarray(img).resize((W, H)))

        sn = _safe_name(name)
        Image.fromarray(img).save(os.path.join(out_dir, f"{PREFIX}__{sn}__orig.png"))
        Image.fromarray(_blend(img, stuff_m, (80, 200, 80))).save(
            os.path.join(out_dir, f"{PREFIX}__{sn}__stuff.png"))
        Image.fromarray(_blend(img, sky_m, (80, 150, 250))).save(
            os.path.join(out_dir, f"{PREFIX}__{sn}__sky.png"))
        Image.fromarray(_blend(img, dist_m, (250, 200, 80))).save(
            os.path.join(out_dir, f"{PREFIX}__{sn}__undistort.png"))
        print(f"saved mask overlays for {name}")

    print(f"[6] done, {len(sel)} frames -> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", required=True, help="masks.pkl path")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--image-root", default=None,
                    help="image root dir (default: dir of masks.pkl)")
    args = ap.parse_args()
    make_plots(args.masks, args.out, k=args.k, image_root=args.image_root)


if __name__ == "__main__":
    main()
