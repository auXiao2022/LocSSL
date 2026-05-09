"""GPU helpers: load scene/gaussians, render, frame matching."""
from __future__ import annotations

import os
import sys
from argparse import Namespace
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# project root must be on sys.path so 'scene', 'gaussian_renderer', etc resolve
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from scene import Scene  # noqa: E402
from scene.gaussian_model import GaussianModel  # noqa: E402
from gaussian_renderer import render_gsplat  # noqa: E402


def load_cfg(model_path: str) -> Namespace:
    with open(os.path.join(model_path, "cfg_args")) as f:
        return eval(f.read(), {"Namespace": Namespace})


def load_scene_and_gaussians(model_path: str, load_iter: int = 2000):
    args = load_cfg(model_path)
    gaussians = GaussianModel(args.sh_degree)
    scene = Scene(args, gaussians, load_iteration=load_iter, shuffle=False)
    bg = (torch.ones if args.white_background else torch.zeros)(3, device="cuda")
    return args, scene, gaussians, bg


def safe_frame_id(name: str) -> str:
    return name.replace("/", "_").replace("\\", "_").rsplit(".", 1)[0]


def build_name_to_cam(scene) -> Dict[str, "object"]:
    out = {}
    for c in scene.getTestCameras():
        out[c.image_name] = c
        # also without extension
        out[c.image_name.rsplit(".", 1)[0]] = c
    return out


def find_cam_for_entry(name: str, name_to_cam) -> "object | None":
    if name in name_to_cam:
        return name_to_cam[name]
    base = name.rsplit(".", 1)[0]
    if base in name_to_cam:
        return name_to_cam[base]
    # fuzzy
    for k, v in name_to_cam.items():
        if k.endswith(name) or name.endswith(k) or k.endswith(base) or base.endswith(k):
            return v
    return None


def render_rgb(cam, gaussians, args, bg) -> np.ndarray:
    """Return rendered RGB as uint8 HWC matching cam.original_image size."""
    with torch.no_grad():
        pkg = render_gsplat(
            cam, gaussians, bg,
            rgb_only=True,
            norm_feat_bf_render=args.norm_before_render,
            longest_edge=args.longest_edge,
            rasterize_mode="antialiased",
        )
    rd = pkg["render"].clamp(0, 1)
    gt_t = cam.original_image.cuda()
    H, W = gt_t.shape[1], gt_t.shape[2]
    if rd.shape[1:] != (H, W):
        rd = F.interpolate(rd.unsqueeze(0), size=(H, W),
                           mode="bilinear", align_corners=False).squeeze(0)
    return (rd.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)


def gt_rgb(cam) -> np.ndarray:
    gt = cam.original_image.cuda().clamp(0, 1)
    return (gt.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)


def diff_heatmap(gt_u8: np.ndarray, rd_u8: np.ndarray) -> np.ndarray:
    """Per-pixel L1 in [0,1]."""
    return np.abs(gt_u8.astype(np.float32) - rd_u8.astype(np.float32)).mean(axis=2) / 255.0
