"""Task 4: Landmarks projection overlay + global 3D scatter.

Per selected frame:
  04_landmarks__{frame}__overlay_landmarks.png  (GT + landmarks colored by depth)
  04_landmarks__{frame}__overlay_all.png        (GT + all gaussian centers, gray)

Global:
  04_landmarks__scatter_XZ.png
  04_landmarks__scatter_XY.png
"""
from __future__ import annotations

import argparse
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw

from .io_utils import ensure_dir
from .render_utils import (
    build_name_to_cam,
    gt_rgb,
    load_scene_and_gaussians,
    safe_frame_id,
)

# imports from project utils (resolved by render_utils sys.path insert)
from utils.graphics_utils import fov2focal  # noqa: E402

PREFIX = "04_landmarks"


def _project(xyz, viewmat_w2c, K, W, H):
    ones = torch.ones(xyz.shape[0], 1, device=xyz.device)
    homo = torch.cat([xyz, ones], dim=-1)
    cam = (viewmat_w2c @ homo.T)[:3]
    depth = cam[2]
    xy = (K @ (cam / depth.clamp(min=1e-6)))[:2].T
    mask = (depth > 0) & (xy[:, 0] >= 0) & (xy[:, 0] < W) & (xy[:, 1] >= 0) & (xy[:, 1] < H)
    return xy, depth, mask


def _depth_color(d_cpu):
    d = d_cpu.numpy()
    lo, hi = np.percentile(d, 5), np.percentile(d, 95)
    d = np.clip((d - lo) / (hi - lo + 1e-8), 0, 1)
    r = (255 * (1 - d)).astype(np.uint8)
    b = (255 * d).astype(np.uint8)
    g = np.full_like(r, 80)
    return np.stack([r, g, b], axis=1)


def _draw_dots(img, xy, colors=None, radius=2):
    im = Image.fromarray(img).convert("RGB")
    draw = ImageDraw.Draw(im)
    for i in range(xy.shape[0]):
        x, y = float(xy[i, 0]), float(xy[i, 1])
        c = tuple(int(v) for v in colors[i]) if colors is not None else (255, 60, 60)
        draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=c, outline=c)
    return np.array(im)


def _select_frame_idxs(n_cams: int, k: int):
    if k >= n_cams:
        return list(range(n_cams))
    return list(np.linspace(0, n_cams - 1, k, dtype=int))


def make_plots(model_path: str, out_dir: str, k: int = 5,
               load_iter: int = 2000, max_all_dots: int = 8000):
    ensure_dir(out_dir)
    args, scene, gaussians, _ = load_scene_and_gaussians(model_path, load_iter=load_iter)

    idx_path = os.path.join(model_path, "detector", "sampled_idx.pkl")
    if not os.path.exists(idx_path):
        print(f"[skip 4] {idx_path} not found")
        return
    sampled_idx = pickle.load(open(idx_path, "rb"))
    sampled_idx = sampled_idx.cuda() if isinstance(sampled_idx, torch.Tensor) \
        else torch.tensor(sampled_idx).cuda()
    all_xyz = gaussians.get_xyz.detach()
    lm_xyz = all_xyz[sampled_idx]
    print(f"landmarks: {sampled_idx.numel()} / total {all_xyz.shape[0]}")

    test_cams = scene.getTestCameras()
    sel = _select_frame_idxs(len(test_cams), k)

    for ci in sel:
        cam = test_cams[ci]
        gt = gt_rgb(cam)
        H, W = gt.shape[:2]
        viewmat = cam.world_view_transform.transpose(0, 1).cuda()
        fx = fov2focal(cam.FoVx, W); fy = fov2focal(cam.FoVy, H)
        K = torch.tensor([[fx, 0, W / 2], [0, fy, H / 2], [0, 0, 1]],
                         dtype=torch.float32, device="cuda")

        # all gaussian centers (gray) -- subsample for clarity
        xy_all, _, m_all = _project(all_xyz, viewmat, K, W, H)
        xy_all_v = xy_all[m_all].cpu().numpy()
        if xy_all_v.shape[0] > max_all_dots:
            sub = np.random.default_rng(42).choice(xy_all_v.shape[0], max_all_dots, replace=False)
            xy_all_v = xy_all_v[sub]
        gray = np.full((xy_all_v.shape[0], 3), 180, dtype=np.uint8)
        all_overlay = _draw_dots(gt.copy(), xy_all_v, gray, radius=1)

        # landmarks (colored by depth)
        xy_lm, d_lm, m_lm = _project(lm_xyz, viewmat, K, W, H)
        xy_lm_v = xy_lm[m_lm].cpu().numpy()
        colors_lm = _depth_color(d_lm[m_lm].cpu())
        lm_overlay = _draw_dots(gt.copy(), xy_lm_v, colors_lm, radius=2)

        frame = safe_frame_id(cam.image_name)
        Image.fromarray(gt).save(
            os.path.join(out_dir, f"{PREFIX}__{frame}__gt.png"))
        Image.fromarray(all_overlay).save(
            os.path.join(out_dir, f"{PREFIX}__{frame}__overlay_all.png"))
        Image.fromarray(lm_overlay).save(
            os.path.join(out_dir, f"{PREFIX}__{frame}__overlay_landmarks.png"))
        print(f"  saved landmarks overlay for {frame}  "
              f"(all_vis={int(m_all.sum())}, lm_vis={int(m_lm.sum())})")

    # global scatter (X-Z and X-Y)
    xyz_np = all_xyz.cpu().numpy()
    lm_np = lm_xyz.cpu().numpy()

    for axes_pair, name, invert_y in [((0, 2), "XZ", False), ((0, 1), "XY", True)]:
        a, b = axes_pair
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.scatter(xyz_np[:, a], xyz_np[:, b], s=0.3, c="lightgray", alpha=0.5,
                   label=f"all {xyz_np.shape[0]} gaussians")
        ax.scatter(lm_np[:, a], lm_np[:, b], s=1.2, c="red", alpha=0.7,
                   label=f"{lm_np.shape[0]} landmarks")
        ax.set_xlabel("XYZ"[a]); ax.set_ylabel("XYZ"[b])
        ax.set_title(f"Landmarks bird-eye ({'XYZ'[a]}-{'XYZ'[b]})")
        ax.set_aspect("equal", adjustable="datalim")
        if invert_y:
            ax.invert_yaxis()
        ax.legend()
        fig.tight_layout()
        out = os.path.join(out_dir, f"{PREFIX}__scatter_{name}.png")
        fig.savefig(out, dpi=140)
        plt.close(fig)
        print(f"saved: {out}")
    print(f"[4] done -> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--load-iter", type=int, default=2000)
    args = ap.parse_args()
    make_plots(args.model_path, args.out, k=args.k, load_iter=args.load_iter)


if __name__ == "__main__":
    main()
