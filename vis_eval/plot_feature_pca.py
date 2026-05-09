"""Task 5: Feature PCA visualization.

Per selected frame, save:
  05_feat_pca__{frame}__gt.png            (GT image, resized to feature map size)
  05_feat_pca__{frame}__rendered_rgb.png  (rendered RGB at feature map size)
  05_feat_pca__{frame}__sp_pca.png        (SuperPoint feature -> PCA RGB)
  05_feat_pca__{frame}__rendered_pca.png  (rendered gaussian feature -> PCA RGB)
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .io_utils import ensure_dir
from .render_utils import load_scene_and_gaussians, safe_frame_id

# project imports
from gaussian_renderer import render_gsplat  # noqa: E402
from encoders.feature_extractor import FeatureExtractor  # noqa: E402

PREFIX = "05_feat_pca"


def _pca_to_rgb(feat_chw: torch.Tensor) -> np.ndarray:
    C, H, W = feat_chw.shape
    flat = feat_chw.reshape(C, -1).T.float()
    flat = flat - flat.mean(0, keepdim=True)
    _, _, V = torch.pca_lowrank(flat, q=3)
    rgb = flat @ V[:, :3]
    lo, hi = rgb.amin(0, keepdim=True), rgb.amax(0, keepdim=True)
    rgb = (rgb - lo) / (hi - lo + 1e-8)
    return (rgb.reshape(H, W, 3).cpu().numpy() * 255).astype(np.uint8)


def _select(n: int, k: int):
    if k >= n:
        return list(range(n))
    return list(np.linspace(0, n - 1, k, dtype=int))


def make_plots(model_path: str, out_dir: str, k: int = 5, load_iter: int = 2000):
    ensure_dir(out_dir)
    args, scene, gaussians, _ = load_scene_and_gaussians(model_path, load_iter=load_iter)
    extractor = FeatureExtractor(args.feature_type).cuda().eval()
    bg = torch.zeros(3, device="cuda")

    cams = scene.getTestCameras()
    sel = _select(len(cams), k)

    grid_rows = []  # each row: 4 columns (gt | rendered_rgb | sp_pca | rendered_pca)

    for ci in sel:
        cam = cams[ci]
        frame = safe_frame_id(cam.image_name)
        gt_img = cam.original_image.cuda()
        with torch.no_grad():
            sp_feat = extractor(gt_img[None])["feature_map"]
            pkg = render_gsplat(
                cam, gaussians, bg,
                rgb_only=False,
                norm_feat_bf_render=args.norm_before_render,
                longest_edge=args.longest_edge,
                rasterize_mode="antialiased",
            )
        rd_rgb = pkg["render"]
        rd_feat = pkg["feature_map"]
        H, W = rd_feat.shape[1], rd_feat.shape[2]

        sp_feat_r = F.interpolate(sp_feat, size=(H, W), mode="bilinear", align_corners=False)[0]
        sp_feat_r = F.normalize(sp_feat_r, p=2, dim=0)
        gt_r = F.interpolate(gt_img.unsqueeze(0), size=(H, W),
                             mode="bilinear", align_corners=False)[0]

        sp_rgb = _pca_to_rgb(sp_feat_r)
        rd_pca = _pca_to_rgb(rd_feat)
        rd_rgb_u = (rd_rgb.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        gt_u = (gt_r.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

        Image.fromarray(gt_u).save(
            os.path.join(out_dir, f"{PREFIX}__{frame}__gt.png"))
        Image.fromarray(rd_rgb_u).save(
            os.path.join(out_dir, f"{PREFIX}__{frame}__rendered_rgb.png"))
        Image.fromarray(sp_rgb).save(
            os.path.join(out_dir, f"{PREFIX}__{frame}__sp_pca.png"))
        Image.fromarray(rd_pca).save(
            os.path.join(out_dir, f"{PREFIX}__{frame}__rendered_pca.png"))
        # row for grid: 4 columns at identical (H, W)
        row = np.concatenate([gt_u, rd_rgb_u, sp_rgb, rd_pca], axis=1)
        grid_rows.append(row)
        print(f"  saved feature PCA for {frame} @ {H}x{W}")

    if grid_rows:
        Hmin = min(r.shape[0] for r in grid_rows)
        grid_rows = [r[:Hmin] for r in grid_rows]
        grid = np.concatenate(grid_rows, axis=0)
        grid_path = os.path.join(out_dir, f"{PREFIX}__grid.png")
        Image.fromarray(grid).save(grid_path)
        print(f"  saved grid -> {grid_path}  "
              f"(rows={len(grid_rows)}, columns: GT | Rendered RGB | SP-PCA | Rendered-PCA)")
    print(f"[5] done -> {out_dir}")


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
