"""Visualize 16384 landmarks: project onto test images + 3-view bird's eye / 3D scatter."""
import os
import sys
import pickle
import torch
import numpy as np
from PIL import Image, ImageDraw
from argparse import Namespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scene import Scene
from scene.gaussian_model import GaussianModel
from utils.graphics_utils import fov2focal


def load_cfg(model_path):
    with open(os.path.join(model_path, "cfg_args")) as f:
        return eval(f.read(), {"Namespace": Namespace})


def project_points(xyz, viewmat_w2c, K, W, H):
    """xyz: [N, 3] world. returns: xy [M, 2] (in image), depths [M], mask [N]."""
    ones = torch.ones(xyz.shape[0], 1, device=xyz.device)
    homo = torch.cat([xyz, ones], dim=-1)              # [N, 4]
    cam = (viewmat_w2c @ homo.T)[:3]                   # [3, N]
    depth = cam[2]
    xy_norm = cam / depth.clamp(min=1e-6)
    xy = (K @ xy_norm)[:2].T                           # [N, 2]
    mask = (depth > 0) & (xy[:, 0] >= 0) & (xy[:, 0] < W) & (xy[:, 1] >= 0) & (xy[:, 1] < H)
    return xy, depth, mask


def draw_dots(img_np, xy, colors=None, radius=2):
    img = Image.fromarray(img_np).convert("RGB")
    draw = ImageDraw.Draw(img)
    for i in range(xy.shape[0]):
        x, y = float(xy[i, 0]), float(xy[i, 1])
        c = tuple(int(v) for v in colors[i]) if colors is not None else (255, 60, 60)
        draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=c, outline=c)
    return np.array(img)


def depth_to_color(d):
    """depth -> red(near) to blue(far). d: 1D tensor on cpu."""
    d = d.numpy()
    lo, hi = np.percentile(d, 5), np.percentile(d, 95)
    d = np.clip((d - lo) / (hi - lo + 1e-8), 0, 1)
    # red (near) -> blue (far)
    r = (255 * (1 - d)).astype(np.uint8)
    b = (255 * d).astype(np.uint8)
    g = np.full_like(r, 80)
    return np.stack([r, g, b], axis=1)


def main():
    model_path = "map_7scenes/chess_mini"
    out_dir = os.path.join(model_path, "vis_landmarks")
    os.makedirs(out_dir, exist_ok=True)

    args = load_cfg(model_path)
    gaussians = GaussianModel(args.sh_degree)
    scene = Scene(args, gaussians, load_iteration=2000, shuffle=False)

    # load the 16384 landmark indices
    idx_path = os.path.join(model_path, "detector", "sampled_idx.pkl")
    sampled_idx = pickle.load(open(idx_path, "rb"))
    if isinstance(sampled_idx, torch.Tensor):
        sampled_idx = sampled_idx.cuda()
    else:
        sampled_idx = torch.tensor(sampled_idx).cuda()
    print(f"landmarks: {sampled_idx.numel()}  / total gaussians: {gaussians.get_xyz.shape[0]}")

    all_xyz = gaussians.get_xyz.detach()
    lm_xyz = all_xyz[sampled_idx]

    # ---------- PART 1: project to 3 test views + overlay ----------
    test_cams = scene.getTestCameras()
    view_idxs = [0, len(test_cams) // 2, len(test_cams) - 1]

    rows = []
    for vi in view_idxs:
        cam = test_cams[vi]
        gt = cam.original_image.cuda().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        gt = (gt * 255).astype(np.uint8)
        H, W = gt.shape[:2]

        viewmat_w2c = cam.world_view_transform.transpose(0, 1).cuda()  # [4,4]
        fx = fov2focal(cam.FoVx, W)
        fy = fov2focal(cam.FoVy, H)
        K = torch.tensor(
            [[fx, 0, W / 2], [0, fy, H / 2], [0, 0, 1]],
            dtype=torch.float32, device="cuda"
        )

        # project ALL gaussians (light gray dots)
        xy_all, d_all, m_all = project_points(all_xyz, viewmat_w2c, K, W, H)
        # project landmarks (colored by depth)
        xy_lm, d_lm, m_lm = project_points(lm_xyz, viewmat_w2c, K, W, H)

        xy_all_v = xy_all[m_all].cpu().numpy()
        xy_lm_v = xy_lm[m_lm].cpu().numpy()
        d_lm_v = d_lm[m_lm].cpu()
        colors_lm = depth_to_color(d_lm_v)

        # subsample all-gaussians for clarity (max 8000)
        if xy_all_v.shape[0] > 8000:
            sub = np.random.choice(xy_all_v.shape[0], 8000, replace=False)
            xy_all_v = xy_all_v[sub]

        # left: GT + all gaussians (gray)
        gray = np.full((xy_all_v.shape[0], 3), 180, dtype=np.uint8)
        left = draw_dots(gt.copy(), xy_all_v, gray, radius=1)
        # middle: GT + landmarks (colored by depth)
        mid = draw_dots(gt.copy(), xy_lm_v, colors_lm, radius=2)
        # right: just GT for ref
        right = gt.copy()

        row = np.concatenate([left, mid, right], axis=1)
        rows.append(row)
        print(f"view {cam.image_name}: all_vis={m_all.sum().item()}, lm_vis={m_lm.sum().item()}")

    Hmin = min(r.shape[0] for r in rows)
    rows = [r[:Hmin] for r in rows]
    grid = np.concatenate(rows, axis=0)
    out = os.path.join(out_dir, "landmark_overlay.png")
    Image.fromarray(grid).save(out)
    print(f"Saved overlay: {out}")
    print("Columns: 1. All gaussians (gray) | 2. 16384 Landmarks (red=near, blue=far) | 3. GT")

    # ---------- PART 2: top-down (XZ) bird's eye ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    xyz_np = all_xyz.cpu().numpy()
    lm_np = lm_xyz.cpu().numpy()

    axs[0].scatter(xyz_np[:, 0], xyz_np[:, 2], s=0.3, c="lightgray", alpha=0.5, label="all 189k gaussians")
    axs[0].scatter(lm_np[:, 0], lm_np[:, 2], s=1.2, c="red", alpha=0.7, label="16384 landmarks")
    axs[0].set_title("Bird's-eye view (X-Z plane)")
    axs[0].set_xlabel("X"); axs[0].set_ylabel("Z")
    axs[0].legend(); axs[0].set_aspect("equal")

    axs[1].scatter(xyz_np[:, 0], xyz_np[:, 1], s=0.3, c="lightgray", alpha=0.5)
    axs[1].scatter(lm_np[:, 0], lm_np[:, 1], s=1.2, c="red", alpha=0.7)
    axs[1].set_title("Front view (X-Y plane)")
    axs[1].set_xlabel("X"); axs[1].set_ylabel("Y")
    axs[1].set_aspect("equal"); axs[1].invert_yaxis()

    plt.tight_layout()
    out2 = os.path.join(out_dir, "landmark_3d.png")
    plt.savefig(out2, dpi=130)
    print(f"Saved 3D scatter: {out2}")


if __name__ == "__main__":
    main()
