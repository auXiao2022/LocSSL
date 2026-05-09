"""Visualize Feature Gaussian: render feature map, PCA to RGB, side-by-side with SuperPoint feat map."""
import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from argparse import Namespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scene import Scene
from scene.gaussian_model import GaussianModel
from gaussian_renderer import render_gsplat
from encoders.feature_extractor import FeatureExtractor
from utils.image_utils import get_resolution_from_longest_edge


def load_cfg(model_path):
    with open(os.path.join(model_path, "cfg_args")) as f:
        return eval(f.read(), {"Namespace": Namespace})


def pca_to_rgb(feat_chw):
    """feat_chw: [C, H, W] -> uint8 [H, W, 3]"""
    C, H, W = feat_chw.shape
    flat = feat_chw.reshape(C, -1).T.float()  # [H*W, C]
    # center
    flat = flat - flat.mean(0, keepdim=True)
    U, S, V = torch.pca_lowrank(flat, q=3)
    rgb = flat @ V[:, :3]
    # normalize to [0,1]
    lo, hi = rgb.amin(0, keepdim=True), rgb.amax(0, keepdim=True)
    rgb = (rgb - lo) / (hi - lo + 1e-8)
    rgb = rgb.reshape(H, W, 3).cpu().numpy()
    return (rgb * 255).astype(np.uint8)


def main():
    model_path = "map_7scenes/chess_mini"
    out_dir = os.path.join(model_path, "vis_feature")
    os.makedirs(out_dir, exist_ok=True)

    args = load_cfg(model_path)

    gaussians = GaussianModel(args.sh_degree)
    scene = Scene(args, gaussians, load_iteration=2000, shuffle=False)
    bg = torch.zeros(3, device="cuda")

    extractor = FeatureExtractor(args.feature_type).cuda().eval()

    test_cams = scene.getTestCameras()
    # pick 3 test views
    idxs = [0, len(test_cams) // 2, len(test_cams) - 1]

    rows = []
    for i, ci in enumerate(idxs):
        cam = test_cams[ci]
        gt_img = cam.original_image.cuda()

        # 1) SuperPoint feature map on query image
        with torch.no_grad():
            sp_feat = extractor(gt_img[None])["feature_map"]   # [1, C, H', W']
        sp_feat = F.interpolate(
            sp_feat, size=(gt_img.shape[1], gt_img.shape[2]),
            mode="bilinear", align_corners=False
        )[0]
        sp_feat = F.normalize(sp_feat, p=2, dim=0)

        # 2) Rendered feature map from Feature Gaussian
        with torch.no_grad():
            pkg = render_gsplat(
                cam, gaussians, bg,
                rgb_only=False,
                norm_feat_bf_render=args.norm_before_render,
                longest_edge=args.longest_edge,
                rasterize_mode="antialiased",
            )
        rd_rgb = pkg["render"]          # [3, H, W]
        rd_feat = pkg["feature_map"]    # [C, H, W]

        # resize sp_feat to match rendered size
        H, W = rd_feat.shape[1], rd_feat.shape[2]
        sp_feat_r = F.interpolate(
            sp_feat.unsqueeze(0), size=(H, W),
            mode="bilinear", align_corners=False
        )[0]
        gt_rgb = F.interpolate(
            gt_img.unsqueeze(0), size=(H, W),
            mode="bilinear", align_corners=False
        )[0]

        sp_rgb = pca_to_rgb(sp_feat_r)     # query feat vis
        rd_fvis = pca_to_rgb(rd_feat)       # rendered feat vis
        rd_rgb_u8 = (rd_rgb.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        gt_rgb_u8 = (gt_rgb.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

        # columns: query SP feat | rendered feat | rendered RGB | GT RGB
        row = np.concatenate([sp_rgb, rd_fvis, rd_rgb_u8, gt_rgb_u8], axis=1)
        rows.append(row)
        Image.fromarray(row).save(os.path.join(out_dir, f"{i:02d}_row.png"))
        print(f"[{i+1}/{len(idxs)}] {cam.image_name}")

    Hmin = min(r.shape[0] for r in rows)
    rows = [r[:Hmin] for r in rows]
    grid = np.concatenate(rows, axis=0)
    out_path = os.path.join(out_dir, "feature_grid.png")
    Image.fromarray(grid).save(out_path)
    print(f"\nSaved: {out_path}")
    print("Columns (left -> right):")
    print("  1. Query SuperPoint feature map (PCA to RGB)")
    print("  2. Rendered Feature Gaussian feat map (PCA to RGB)")
    print("  3. Rendered RGB")
    print("  4. Ground Truth RGB")


if __name__ == "__main__":
    main()
