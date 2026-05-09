"""Comprehensive visualization analysis for map_cambridge/ShopFacade_mini.

Produces 6 figures under map_cambridge/ShopFacade_mini/vis_analysis/:
  1. error_distribution.png  - AE/TE histograms + scatter (AE vs TE)
  2. error_per_frame.png     - errors along test frame order
  3. trajectory_error.png    - bird's-eye test cam trajectory colored by TE
  4. best_worst_cases.png    - GT | rendered | error for 3 best + 3 worst TE views
  5. landmarks_overlay.png   - 16384 sampled landmarks projected on test views
  6. feature_pca.png         - SuperPoint feat vs rendered feat (PCA to RGB)
  7. masks_sample.png        - stuff/sky/undistort mask overlay for 3 images
"""
import os
import re
import sys
import pickle
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image, ImageDraw
from argparse import Namespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scene import Scene
from scene.gaussian_model import GaussianModel
from gaussian_renderer import render_gsplat
from encoders.feature_extractor import FeatureExtractor
from utils.graphics_utils import fov2focal


MODEL_PATH = "map_cambridge/ShopFacade_mini"
EVAL_LOG = "shopfacade_mini_eval.log"
MASKS_PATH = "datasets/cambridge/ShopFacade/processed/masks.pkl"
OUT_DIR = os.path.join(MODEL_PATH, "vis_analysis")
LOAD_ITER = 2000


def load_cfg(model_path):
    with open(os.path.join(model_path, "cfg_args")) as f:
        return eval(f.read(), {"Namespace": Namespace})


def parse_eval_log(path):
    """Return list of dicts: [{name, ae, te, inliers}, ...] in log order (dense branch)."""
    entries = []
    cur = None
    for line in open(path):
        m1 = re.match(r"Localize image:\s*(\S+)", line)
        m2 = re.match(r"AE:\s*([\d.]+)deg,\s*TE:\s*([\d.]+)cm,\s*inliers:\s*(\d+)", line)
        if m1:
            cur = {"name": m1.group(1).strip()}
        elif m2 and cur is not None:
            cur["ae"] = float(m2.group(1))
            cur["te"] = float(m2.group(2))
            cur["inliers"] = int(m2.group(3))
            entries.append(cur)
            cur = None
    return entries


def fig1_error_distribution(entries, out_path):
    ae = np.array([e["ae"] for e in entries])
    te = np.array([e["te"] for e in entries])
    inl = np.array([e["inliers"] for e in entries])

    fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))

    # AE hist
    axs[0].hist(ae, bins=30, color="#4a90d9", edgecolor="black", alpha=0.85)
    axs[0].axvline(np.median(ae), color="red", ls="--", lw=1.5, label=f"median={np.median(ae):.3f}°")
    axs[0].set_title("Rotation Error (°)"); axs[0].set_xlabel("AE (deg)"); axs[0].set_ylabel("count")
    axs[0].legend()

    # TE hist
    axs[1].hist(te, bins=30, color="#d9664a", edgecolor="black", alpha=0.85)
    axs[1].axvline(np.median(te), color="red", ls="--", lw=1.5, label=f"median={np.median(te):.2f}cm")
    axs[1].axvline(2, color="green", ls=":", lw=1, alpha=0.6, label="2cm")
    axs[1].axvline(5, color="orange", ls=":", lw=1, alpha=0.6, label="5cm")
    axs[1].set_title("Translation Error (cm)"); axs[1].set_xlabel("TE (cm)")
    axs[1].legend()

    # AE vs TE scatter (color = inliers)
    sc = axs[2].scatter(ae, te, c=inl, cmap="viridis", s=30, edgecolor="k", linewidth=0.3)
    axs[2].axhline(2, color="green", ls=":", alpha=0.5)
    axs[2].axhline(5, color="orange", ls=":", alpha=0.5)
    axs[2].axvline(0.5, color="purple", ls=":", alpha=0.5)
    axs[2].set_xlabel("AE (deg)"); axs[2].set_ylabel("TE (cm)")
    axs[2].set_title(f"Per-image Error (n={len(entries)})")
    plt.colorbar(sc, ax=axs[2], label="inliers")

    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()
    print(f"[1] saved {out_path}")


def fig2_error_per_frame(entries, out_path):
    ae = np.array([e["ae"] for e in entries])
    te = np.array([e["te"] for e in entries])
    names = [e["name"] for e in entries]
    # seq boundaries
    seqs = [n.split("/")[0] for n in names]
    seq_set = sorted(set(seqs))

    fig, axs = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    x = np.arange(len(entries))
    axs[0].plot(x, te, marker=".", color="#d9664a", linewidth=0.8)
    axs[0].axhline(np.median(te), color="red", ls="--", lw=1, label=f"median {np.median(te):.2f}cm")
    axs[0].set_ylabel("TE (cm)"); axs[0].set_title("Per-frame Localization Error")
    axs[0].legend()

    axs[1].plot(x, ae, marker=".", color="#4a90d9", linewidth=0.8)
    axs[1].axhline(np.median(ae), color="red", ls="--", lw=1, label=f"median {np.median(ae):.3f}°")
    axs[1].set_ylabel("AE (deg)"); axs[1].set_xlabel("frame idx")
    axs[1].legend()

    # shade different sequences
    colors = ["#00000010", "#0000ff10", "#00800010"]
    last = 0
    for i, s in enumerate(seq_set):
        count = sum(1 for ss in seqs if ss == s)
        axs[0].axvspan(last, last + count, color=colors[i % 3])
        axs[1].axvspan(last, last + count, color=colors[i % 3])
        axs[0].text(last + count / 2, axs[0].get_ylim()[1] * 0.9, s, ha="center", fontsize=10)
        last += count

    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()
    print(f"[2] saved {out_path}")


def get_test_cam_positions(scene):
    """Return dict: image_name -> camera center in world (np array [3])."""
    cams = scene.getTestCameras()
    out = {}
    for c in cams:
        # world_view_transform is world-to-camera (transposed), so camera_center is provided
        cc = c.camera_center.detach().cpu().numpy()
        out[c.image_name] = cc
    return out, cams


def fig3_trajectory_error(entries, cam_positions, out_path):
    """Bird's-eye XZ and front XY, colored by TE."""
    # match names (strip extension matching)
    matched = []
    for e in entries:
        key = e["name"].replace(".png", "").replace(".jpg", "")
        cam_key_found = None
        for k in cam_positions:
            kk = k.replace(".png", "").replace(".jpg", "")
            if kk == key or kk.endswith(key) or key.endswith(kk):
                cam_key_found = k
                break
        if cam_key_found is not None:
            matched.append((e, cam_positions[cam_key_found]))
    print(f"    matched {len(matched)}/{len(entries)} test cams for trajectory")

    if len(matched) < 5:
        print("    [warn] too few matches, skipping trajectory plot")
        return

    pts = np.array([m[1] for m in matched])
    te = np.array([m[0]["te"] for m in matched])

    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    for ax, xi, zi, lbl in [(axs[0], 0, 2, "X-Z (bird's eye)"), (axs[1], 0, 1, "X-Y (front)")]:
        sc = ax.scatter(pts[:, xi], pts[:, zi], c=te, cmap="RdYlGn_r", s=40,
                        edgecolor="k", linewidth=0.3, vmin=0, vmax=max(5, np.percentile(te, 95)))
        ax.set_title(f"Test cameras {lbl} (color = TE cm)")
        ax.set_xlabel("X"); ax.set_ylabel("Z" if zi == 2 else "Y")
        ax.set_aspect("equal")
        if zi == 1:
            ax.invert_yaxis()
    plt.colorbar(sc, ax=axs, label="TE (cm)", shrink=0.8)
    plt.savefig(out_path, dpi=140)
    plt.close()
    print(f"[3] saved {out_path}")


def fig4_best_worst(entries, scene, gaussians, args, out_path, k=3):
    """Render 3 best (lowest TE) + 3 worst (highest TE) test cams side-by-side with GT."""
    cams = scene.getTestCameras()
    name_to_cam = {c.image_name: c for c in cams}

    # attach camera to each entry if we can
    entries2 = []
    for e in entries:
        key = e["name"]
        cam = name_to_cam.get(key)
        if cam is None:
            # fuzzy match
            for k2 in name_to_cam:
                if k2.replace(".png", "") == key.replace(".png", ""):
                    cam = name_to_cam[k2]
                    break
        if cam is not None:
            entries2.append((e, cam))

    entries2.sort(key=lambda x: x[0]["te"])
    best = entries2[:k]
    worst = entries2[-k:][::-1]

    bg = torch.ones(3, device="cuda") if args.white_background else torch.zeros(3, device="cuda")

    def render_row(item, label):
        e, cam = item
        with torch.no_grad():
            pkg = render_gsplat(
                cam, gaussians, bg,
                rgb_only=True,
                norm_feat_bf_render=args.norm_before_render,
                longest_edge=args.longest_edge,
                rasterize_mode="antialiased",
            )
        rd = pkg["render"].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        gt = cam.original_image.cuda().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        H, W, _ = gt.shape
        if rd.shape[:2] != (H, W):
            rd_t = torch.from_numpy(rd).permute(2, 0, 1)[None]
            rd = F.interpolate(rd_t, size=(H, W), mode="bilinear").squeeze(0).permute(1, 2, 0).numpy()
        diff = np.abs(rd - gt).mean(axis=2)  # [H,W]
        return gt, rd, diff, e, label

    rows_data = [render_row(b, "BEST") for b in best] + [render_row(w, "WORST") for w in worst]

    n_rows = len(rows_data)
    fig, axs = plt.subplots(n_rows, 3, figsize=(14, 3.3 * n_rows))
    for i, (gt, rd, diff, e, lbl) in enumerate(rows_data):
        axs[i, 0].imshow(gt); axs[i, 0].set_title(f"{lbl} {e['name']}  GT"); axs[i, 0].axis("off")
        axs[i, 1].imshow(rd); axs[i, 1].set_title(f"Rendered (AE={e['ae']:.3f}°, TE={e['te']:.2f}cm)"); axs[i, 1].axis("off")
        im = axs[i, 2].imshow(diff, cmap="hot", vmin=0, vmax=0.5)
        axs[i, 2].set_title(f"|GT - Rendered|  inliers={e['inliers']}"); axs[i, 2].axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close()
    print(f"[4] saved {out_path}")


def project_points(xyz, viewmat_w2c, K, W, H):
    ones = torch.ones(xyz.shape[0], 1, device=xyz.device)
    homo = torch.cat([xyz, ones], dim=-1)
    cam = (viewmat_w2c @ homo.T)[:3]
    depth = cam[2]
    xy = (K @ (cam / depth.clamp(min=1e-6)))[:2].T
    mask = (depth > 0) & (xy[:, 0] >= 0) & (xy[:, 0] < W) & (xy[:, 1] >= 0) & (xy[:, 1] < H)
    return xy, depth, mask


def depth_to_color(d):
    d = d.numpy()
    lo, hi = np.percentile(d, 5), np.percentile(d, 95)
    d = np.clip((d - lo) / (hi - lo + 1e-8), 0, 1)
    r = (255 * (1 - d)).astype(np.uint8)
    b = (255 * d).astype(np.uint8)
    g = np.full_like(r, 80)
    return np.stack([r, g, b], axis=1)


def draw_dots(img_np, xy, colors=None, radius=2):
    img = Image.fromarray(img_np).convert("RGB")
    draw = ImageDraw.Draw(img)
    for i in range(xy.shape[0]):
        x, y = float(xy[i, 0]), float(xy[i, 1])
        c = tuple(int(v) for v in colors[i]) if colors is not None else (255, 60, 60)
        draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=c, outline=c)
    return np.array(img)


def fig5_landmarks(scene, gaussians, model_path, out_path):
    idx_path = os.path.join(model_path, "detector", "sampled_idx.pkl")
    sampled_idx = pickle.load(open(idx_path, "rb"))
    if isinstance(sampled_idx, torch.Tensor):
        sampled_idx = sampled_idx.cuda()
    else:
        sampled_idx = torch.tensor(sampled_idx).cuda()

    all_xyz = gaussians.get_xyz.detach()
    lm_xyz = all_xyz[sampled_idx]
    print(f"    landmarks: {sampled_idx.numel()} / total {all_xyz.shape[0]}")

    cams = scene.getTestCameras()
    view_idxs = [0, len(cams) // 2, len(cams) - 1]

    rows = []
    for vi in view_idxs:
        cam = cams[vi]
        gt = (cam.original_image.cuda().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        H, W = gt.shape[:2]
        viewmat = cam.world_view_transform.transpose(0, 1).cuda()
        fx = fov2focal(cam.FoVx, W); fy = fov2focal(cam.FoVy, H)
        K = torch.tensor([[fx, 0, W / 2], [0, fy, H / 2], [0, 0, 1]],
                         dtype=torch.float32, device="cuda")
        xy_lm, d_lm, m_lm = project_points(lm_xyz, viewmat, K, W, H)
        xy_v = xy_lm[m_lm].cpu().numpy()
        colors = depth_to_color(d_lm[m_lm].cpu())
        overlay = draw_dots(gt.copy(), xy_v, colors, radius=2)
        row = np.concatenate([gt, overlay], axis=1)
        rows.append(row)

    Hmin = min(r.shape[0] for r in rows)
    grid = np.concatenate([r[:Hmin] for r in rows], axis=0)
    Image.fromarray(grid).save(out_path)
    print(f"[5] saved {out_path}  (columns: GT | GT+landmarks)")


def pca_to_rgb(feat_chw):
    C, H, W = feat_chw.shape
    flat = feat_chw.reshape(C, -1).T.float()
    flat = flat - flat.mean(0, keepdim=True)
    U, S, V = torch.pca_lowrank(flat, q=3)
    rgb = flat @ V[:, :3]
    lo, hi = rgb.amin(0, keepdim=True), rgb.amax(0, keepdim=True)
    rgb = (rgb - lo) / (hi - lo + 1e-8)
    return (rgb.reshape(H, W, 3).cpu().numpy() * 255).astype(np.uint8)


def fig6_feature_pca(scene, gaussians, args, out_path):
    extractor = FeatureExtractor(args.feature_type).cuda().eval()
    bg = torch.zeros(3, device="cuda")
    cams = scene.getTestCameras()
    idxs = [0, len(cams) // 2, len(cams) - 1]

    rows = []
    for ci in idxs:
        cam = cams[ci]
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
        gt_rgb = F.interpolate(gt_img.unsqueeze(0), size=(H, W), mode="bilinear")[0]

        sp_rgb = pca_to_rgb(sp_feat_r)
        rd_fv = pca_to_rgb(rd_feat)
        rd_u = (rd_rgb.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        gt_u = (gt_rgb.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        row = np.concatenate([gt_u, rd_u, sp_rgb, rd_fv], axis=1)
        rows.append(row)

    Hmin = min(r.shape[0] for r in rows)
    grid = np.concatenate([r[:Hmin] for r in rows], axis=0)
    Image.fromarray(grid).save(out_path)
    print(f"[6] saved {out_path}  (cols: GT | Rendered RGB | SP feat PCA | Rendered feat PCA)")


def fig7_masks(out_path, k=3):
    if not os.path.exists(MASKS_PATH):
        print(f"    [skip] {MASKS_PATH} not found")
        return
    masks = pickle.load(open(MASKS_PATH, "rb"))
    processed_root = os.path.dirname(MASKS_PATH)

    keys = list(masks.keys())[:k]
    rows = []
    for k_ in keys:
        img_path = os.path.join(processed_root, k_)
        if not os.path.exists(img_path):
            print(f"    [skip img] {img_path}")
            continue
        img = np.array(Image.open(img_path).convert("RGB"))
        obj_m, sky_m, dist_m = [m.numpy().astype(bool) for m in masks[k_]]

        H, W = obj_m.shape
        if img.shape[:2] != (H, W):
            img = np.array(Image.fromarray(img).resize((W, H)))

        # blend overlays
        def blend(base, mask, color, alpha=0.5):
            out = base.copy().astype(np.float32)
            for c in range(3):
                out[..., c] = np.where(mask, (1 - alpha) * out[..., c] + alpha * color[c], out[..., c])
            return out.clip(0, 255).astype(np.uint8)

        obj_v = blend(img, obj_m, (80, 200, 80))
        sky_v = blend(img, sky_m, (80, 150, 250))
        dist_v = blend(img, dist_m, (250, 200, 80))
        row = np.concatenate([img, obj_v, sky_v, dist_v], axis=1)
        rows.append(row)

    if rows:
        Hmin = min(r.shape[0] for r in rows)
        grid = np.concatenate([r[:Hmin] for r in rows], axis=0)
        Image.fromarray(grid).save(out_path)
        print(f"[7] saved {out_path}  (cols: orig | stuff/obj mask | sky mask | undistort valid)")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    entries = parse_eval_log(EVAL_LOG)
    print(f"parsed {len(entries)} eval entries from {EVAL_LOG}")

    # fig 1, 2 need only log
    fig1_error_distribution(entries, os.path.join(OUT_DIR, "1_error_distribution.png"))
    fig2_error_per_frame(entries, os.path.join(OUT_DIR, "2_error_per_frame.png"))
    fig7_masks(os.path.join(OUT_DIR, "7_masks_sample.png"))

    # load scene + gaussians (needed for fig 3,4,5,6)
    print("Loading scene + gaussians ...")
    args = load_cfg(MODEL_PATH)
    gaussians = GaussianModel(args.sh_degree)
    scene = Scene(args, gaussians, load_iteration=LOAD_ITER, shuffle=False)

    cam_positions, _ = get_test_cam_positions(scene)
    fig3_trajectory_error(entries, cam_positions, os.path.join(OUT_DIR, "3_trajectory_error.png"))
    fig4_best_worst(entries, scene, gaussians, args, os.path.join(OUT_DIR, "4_best_worst_cases.png"))
    fig5_landmarks(scene, gaussians, MODEL_PATH, os.path.join(OUT_DIR, "5_landmarks_overlay.png"))
    fig6_feature_pca(scene, gaussians, args, os.path.join(OUT_DIR, "6_feature_pca.png"))

    print("\nAll figures saved under:", OUT_DIR)


if __name__ == "__main__":
    main()
