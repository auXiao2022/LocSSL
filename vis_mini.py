"""Visualize chess_mini training result: render a few test views and compare with GT."""
import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from argparse import Namespace
from arguments import ModelParams
from scene import Scene
from scene.gaussian_model import GaussianModel
from gaussian_renderer import render_gsplat


def load_cfg(model_path):
    with open(os.path.join(model_path, "cfg_args")) as f:
        cfg_str = f.read()
    # parse "Namespace(...)"
    ns = eval(cfg_str, {"Namespace": Namespace})
    return ns


def to_uint8(img_tensor):
    """img_tensor: [3, H, W] in [0,1] -> uint8 HWC"""
    img = img_tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return (img * 255).astype(np.uint8)


def main():
    model_path = "map_7scenes/chess_mini"
    out_dir = os.path.join(model_path, "vis")
    os.makedirs(out_dir, exist_ok=True)

    args = load_cfg(model_path)
    print("Loaded cfg:", args.source_path, args.gaussian_type)

    gaussians = GaussianModel(args.sh_degree)
    scene = Scene(args, gaussians, load_iteration=2000, shuffle=False)

    bg_color = [1, 1, 1] if args.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    test_cams = scene.getTestCameras()
    print(f"test cameras: {len(test_cams)}")
    # pick 5 evenly spaced
    n = 5
    idxs = np.linspace(0, len(test_cams) - 1, n, dtype=int)

    rows = []
    for i, cam_idx in enumerate(idxs):
        cam = test_cams[int(cam_idx)]
        with torch.no_grad():
            pkg = render_gsplat(
                cam, gaussians, background,
                rgb_only=True,
                norm_feat_bf_render=args.norm_before_render,
                longest_edge=args.longest_edge,
                rasterize_mode="antialiased",
            )
        render = pkg["render"]  # [3, H, W]
        gt = cam.original_image.cuda()
        # resize gt to render size
        gt = F.interpolate(gt.unsqueeze(0), size=(render.shape[1], render.shape[2]),
                           mode="bilinear", align_corners=False).squeeze(0)
        # concat horizontally: GT | Render
        row = torch.cat([gt, render], dim=2)
        rows.append(to_uint8(row))
        # save individual
        Image.fromarray(to_uint8(gt)).save(os.path.join(out_dir, f"{i:02d}_gt.png"))
        Image.fromarray(to_uint8(render)).save(os.path.join(out_dir, f"{i:02d}_render.png"))
        print(f"[{i+1}/{n}] saved view {cam.image_name}")

    # stack vertically into one big image
    H = min(r.shape[0] for r in rows)
    rows = [r[:H] for r in rows]
    grid = np.concatenate(rows, axis=0)
    grid_path = os.path.join(out_dir, "compare_grid.png")
    Image.fromarray(grid).save(grid_path)
    print(f"\nSaved comparison grid: {grid_path}")
    print(f"Left half = Ground Truth | Right half = Rendered (2000 iter)")


if __name__ == "__main__":
    main()
