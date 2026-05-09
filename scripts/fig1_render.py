"""Fig.1 — render RGB + Feature(PCA) panels for chess and ShopFacade.

Run on a GPU machine. Outputs go to results/figs/fig1/raw/.
Each scene produces:
    {scene}_rgb.png   — RGB rendering
    {scene}_feat.png  — Feature map rendered, PCA-3 -> RGB
    {scene}_meta.txt  — viewpoint info for reproducibility

The PCA is computed ONCE on the full-resolution feature map, so the same
PCA basis is reused later when we crop in the compose step (Fig.1 needs
consistent colors between full view and crop).
"""
import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from argparse import Namespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scene import Scene
from scene.gaussian_model import GaussianModel
from gaussian_renderer import render_gsplat


# ---------------------------------------------------------------------------
# Scenes to render. Adjust view_idx if the picked frame is uninteresting.
# ---------------------------------------------------------------------------
SCENES = [
    {
        "name": "chess",
        "model_path": "map_7scenes/chess_mini",
        "iteration": 2000,
        "view_split": "test",     # 'train' or 'test'
        "view_idx": 100,          # frame index inside the chosen split
    },
    {
        "name": "shopfacade",
        "model_path": "map_cambridge/ShopFacade_mini",
        "iteration": 2000,
        "view_split": "test",
        "view_idx": 5,
    },
]

OUT_DIR = "results/figs/fig1/raw"


def load_cfg(model_path):
    with open(os.path.join(model_path, "cfg_args")) as f:
        return eval(f.read(), {"Namespace": Namespace})


def pca_to_rgb(feat_chw):
    """[C,H,W] -> uint8 [H,W,3] via PCA-3 with min-max normalization."""
    C, H, W = feat_chw.shape
    flat = feat_chw.reshape(C, -1).T.float()
    flat = flat - flat.mean(0, keepdim=True)
    _, _, V = torch.pca_lowrank(flat, q=3)
    rgb = flat @ V[:, :3]
    lo, hi = rgb.amin(0, keepdim=True), rgb.amax(0, keepdim=True)
    rgb = (rgb - lo) / (hi - lo + 1e-8)
    return (rgb.reshape(H, W, 3).cpu().numpy() * 255).astype(np.uint8)


def to_uint8_chw(img_chw):
    return (img_chw.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def render_scene(cfg, out_dir):
    args = load_cfg(cfg["model_path"])
    gaussians = GaussianModel(args.sh_degree)
    scene = Scene(args, gaussians, load_iteration=cfg["iteration"], shuffle=False)
    bg = torch.zeros(3, device="cuda")

    cams = scene.getTestCameras() if cfg["view_split"] == "test" else scene.getTrainCameras()
    cam = cams[min(cfg["view_idx"], len(cams) - 1)]

    with torch.no_grad():
        pkg = render_gsplat(
            cam, gaussians, bg,
            rgb_only=False,
            norm_feat_bf_render=args.norm_before_render,
            longest_edge=args.longest_edge,
            rasterize_mode="antialiased",
        )
    rgb_u8 = to_uint8_chw(pkg["render"])
    feat_u8 = pca_to_rgb(pkg["feature_map"])

    Image.fromarray(rgb_u8).save(os.path.join(out_dir, f"{cfg['name']}_rgb.png"))
    Image.fromarray(feat_u8).save(os.path.join(out_dir, f"{cfg['name']}_feat.png"))
    with open(os.path.join(out_dir, f"{cfg['name']}_meta.txt"), "w") as f:
        f.write(
            f"scene={cfg['name']} model_path={cfg['model_path']} "
            f"iter={cfg['iteration']} split={cfg['view_split']} "
            f"idx={cfg['view_idx']} image_name={cam.image_name} "
            f"H={rgb_u8.shape[0]} W={rgb_u8.shape[1]}\n"
        )
    print(f"[{cfg['name']}] saved RGB+feat at {rgb_u8.shape[1]}x{rgb_u8.shape[0]}, view={cam.image_name}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for cfg in SCENES:
        render_scene(cfg, OUT_DIR)
    print(f"\nAll panels saved to: {OUT_DIR}")
    print("Next: run scripts/fig1_compose.py")


if __name__ == "__main__":
    main()
