"""Task 2: best/worst (by dense_TE) GT vs Render comparison.

Per selected frame, save 3 separate PNGs (no overwriting):
  02_best_worst__best{rank}_{frame}__gt.png
  02_best_worst__best{rank}_{frame}__render.png
  02_best_worst__best{rank}_{frame}__diff.png
  02_best_worst__worst{rank}_{frame}__gt.png  ... etc.
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .io_utils import ensure_dir, extract_arrays, load_results
from .render_utils import (
    build_name_to_cam,
    diff_heatmap,
    find_cam_for_entry,
    gt_rgb,
    load_scene_and_gaussians,
    render_rgb,
    safe_frame_id,
)

PREFIX = "02_best_worst"


DIFF_VMAX = 0.5
DIFF_CMAP = "hot"


def _diff_to_rgb(diff: np.ndarray, vmax: float = DIFF_VMAX) -> np.ndarray:
    """Apply colormap to diff, return uint8 HxWx3 at EXACT source resolution."""
    d = np.clip(diff / vmax, 0, 1)
    cmap = cm.get_cmap(DIFF_CMAP)
    rgb = cmap(d)[..., :3]  # drop alpha
    return (rgb * 255).astype(np.uint8)


def _save_shared_colorbar(out_path: str, vmax: float = DIFF_VMAX):
    """Save a horizontal colorbar as a standalone reference figure."""
    fig, ax = plt.subplots(figsize=(5, 0.6))
    gradient = np.linspace(0, vmax, 256).reshape(1, -1)
    ax.imshow(gradient, aspect="auto", cmap=DIFF_CMAP, vmin=0, vmax=vmax,
              extent=[0, vmax, 0, 1])
    ax.set_yticks([])
    ax.set_xlabel("|GT - Render| (normalized L1)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_triptych(gt_u8: np.ndarray, rd_u8: np.ndarray, diff_u8: np.ndarray,
                   out_path: str):
    """Concatenate gt | render | diff horizontally at identical resolution."""
    H, W, _ = gt_u8.shape
    if rd_u8.shape[:2] != (H, W):
        rd_u8 = np.array(Image.fromarray(rd_u8).resize((W, H)))
    if diff_u8.shape[:2] != (H, W):
        diff_u8 = np.array(Image.fromarray(diff_u8).resize((W, H)))
    strip = np.concatenate([gt_u8, rd_u8, diff_u8], axis=1)
    Image.fromarray(strip).save(out_path)


def _resize_to_height(img: np.ndarray, target_h: int) -> np.ndarray:
    H, W = img.shape[:2]
    if H == target_h:
        return img
    new_w = int(round(W * target_h / H))
    return np.array(Image.fromarray(img).resize((new_w, target_h), Image.BILINEAR))


def make_plots(model_path: str, results_json: str, out_dir: str,
               k: int = 5, load_iter: int = 2000,
               target_height: int | None = None):
    ensure_dir(out_dir)
    results = load_results(results_json)
    arr = extract_arrays(results)

    print(f"Loading scene+gaussians from {model_path} (iter={load_iter}) ...")
    args, scene, gaussians, bg = load_scene_and_gaussians(model_path, load_iter=load_iter)
    name_to_cam = build_name_to_cam(scene)

    order = np.argsort(arr.dense_te)
    best_idx = order[:k]
    worst_idx = order[-k:][::-1]

    def render_save(group: str, rank: int, idx: int):
        entry = results[int(idx)]
        # results.json doesn't have image name; we need to match by ordering: results follows test cam order
        # In STDLoc eval, results align with getTestCameras order. Use that.
        cams_list = scene.getTestCameras()
        if int(idx) >= len(cams_list):
            print(f"  [skip] idx {idx} >= num test cams {len(cams_list)}")
            return
        cam = cams_list[int(idx)]
        frame = safe_frame_id(cam.image_name)
        gt = gt_rgb(cam)
        rd = render_rgb(cam, gaussians, args, bg)
        diff = diff_heatmap(gt, rd)
        ae = arr.dense_ae[idx]
        te = arr.dense_te[idx]
        tag = f"{group}{rank}_{frame}"
        diff_rgb = _diff_to_rgb(diff)
        if target_height is not None:
            gt = _resize_to_height(gt, target_height)
            rd = _resize_to_height(rd, target_height)
            diff_rgb = _resize_to_height(diff_rgb, target_height)
        Image.fromarray(gt).save(os.path.join(out_dir, f"{PREFIX}__{tag}__gt.png"))
        Image.fromarray(rd).save(os.path.join(out_dir, f"{PREFIX}__{tag}__render.png"))
        Image.fromarray(diff_rgb).save(os.path.join(out_dir, f"{PREFIX}__{tag}__diff.png"))
        _save_triptych(gt, rd, diff_rgb,
                       os.path.join(out_dir, f"{PREFIX}__{tag}__triptych.png"))
        print(f"  saved {tag}  AE={ae:.3f}deg  TE={te:.3f}cm  shape={gt.shape[:2]}")

    print(f"Rendering best-{k} ...")
    for r, i in enumerate(best_idx):
        render_save("best", r + 1, i)
    print(f"Rendering worst-{k} ...")
    for r, i in enumerate(worst_idx):
        render_save("worst", r + 1, i)
    _save_shared_colorbar(os.path.join(out_dir, f"{PREFIX}__diff_colorbar.png"))

    # write index file for traceability
    lines = ["group\trank\tidx\tframe\tdense_AE_deg\tdense_TE_cm"]
    cams_list = scene.getTestCameras()
    for grp, idxs in [("best", best_idx), ("worst", worst_idx)]:
        for r, i in enumerate(idxs):
            i = int(i)
            fr = safe_frame_id(cams_list[i].image_name) if i < len(cams_list) else "?"
            lines.append(f"{grp}\t{r+1}\t{i}\t{fr}\t{arr.dense_ae[i]:.4f}\t{arr.dense_te[i]:.4f}")
    with open(os.path.join(out_dir, f"{PREFIX}__index.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[2] done -> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--load-iter", type=int, default=2000)
    ap.add_argument("--target-height", type=int, default=None,
                    help="resize GT/Render/Diff to this height (keeping aspect); "
                         "use for cross-dataset paper layout (e.g. 480).")
    args = ap.parse_args()
    make_plots(args.model_path, args.results, args.out,
               k=args.k, load_iter=args.load_iter,
               target_height=args.target_height)


if __name__ == "__main__":
    main()
