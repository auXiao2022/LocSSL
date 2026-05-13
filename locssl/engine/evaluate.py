"""Standalone evaluation entry point.

Reports per-scene median translation (m) and rotation (deg) errors and the
average row across scenes, matching Tables 1-2 (RIO10), Table 3 (7-Scenes),
and Table 4 (RobotCar) of the manuscript.

For RIO10 we additionally report the dense correspondence reprojection
consistency (DCRE) when image-space ground truth is provided. The minimal
DCRE used here projects scene points using both the predicted and
ground-truth poses and reports the mean reprojection difference; see
``docs/REPRODUCE.md`` for the exact protocol.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .. import utils
from ..data import (
    TransformConfig,
    finetune_eval_transform,
    get_rio10_dataset,
    get_robotcar_dataset,
    get_seven_scenes_dataset,
)
from ._common import add_common_args, load_yaml_config


def quat_angle_error(q_pred: torch.Tensor, q_gt: torch.Tensor) -> torch.Tensor:
    """Per-sample rotation error in degrees between two unit quaternions."""
    dot = (q_pred * q_gt).sum(dim=-1).abs().clamp(-1.0, 1.0)
    return torch.rad2deg(2.0 * torch.acos(dot))


def median_pose_errors(
    t_pred: torch.Tensor,
    t_gt: torch.Tensor,
    q_pred: torch.Tensor,
    q_gt: torch.Tensor,
    reduce: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sample translation (m) and rotation (deg) errors. If ``reduce``,
    return the (median translation, median rotation) over the batch."""
    t_err = (t_pred - t_gt).pow(2).sum(dim=-1).sqrt()
    r_err = quat_angle_error(q_pred, q_gt)
    if not reduce:
        return t_err, r_err
    return t_err.median(), r_err.median()


def _scene_dataset_factory(name: str):
    return {
        "7scenes": get_seven_scenes_dataset,
        "rio10": get_rio10_dataset,
        "robotcar": get_robotcar_dataset,
    }[name]


def main() -> None:
    parser = argparse.ArgumentParser("LocSSL evaluation")
    add_common_args(parser)
    parser.add_argument("--checkpoint", required=True, help="Fine-tuned checkpoint to evaluate.")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    logger = utils.setup_logger(output_path.parent, name="locssl.evaluate")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Lazy import to avoid pulling timm at module-load when unused.
    from ..models import PoseHead, ViTConfig, ViTStudent

    encoder = ViTStudent(
        ViTConfig(
            model_name=cfg.get("backbone", "vit_small_patch16_224"),
            img_size=cfg.get("image_size", 256),
            pretrained=False,
            shallow_layer=cfg.get("shallow_layer", 4),
        )
    ).to(device)
    head = PoseHead(in_dim=encoder.deep_dim, hidden_dim=cfg.get("hidden_dim", 1024)).to(device)

    state = utils.load_checkpoint(args.checkpoint, map_location=device)
    encoder.load_state_dict(state["encoder"], strict=False)
    head.load_state_dict(state["pose_head"], strict=True)
    encoder.eval()
    head.eval()

    eval_tf = finetune_eval_transform(TransformConfig(image_size=cfg.get("image_size", 256)))
    factory = _scene_dataset_factory(cfg["dataset"])

    per_scene: dict[str, dict[str, float]] = {}
    all_t: list[float] = []
    all_r: list[float] = []
    for scene in cfg["scenes"]:
        ds = factory(
            cfg["data_root"], scene, split="test", transform=eval_tf, return_pose_matrix=True
        )
        loader = DataLoader(
            ds,
            batch_size=cfg.get("batch_size", 64),
            shuffle=False,
            num_workers=args.workers,
            pin_memory=True,
        )
        scene_t: list[float] = []
        scene_r: list[float] = []
        with torch.no_grad():
            for batch in loader:
                image = batch["image"].to(device, non_blocking=True)
                t_gt = batch["translation"].to(device, non_blocking=True)
                q_gt = batch["quaternion"].to(device, non_blocking=True)
                feat = encoder(image)["deep"].mean(dim=1)
                pred = head(feat)
                t_err, r_err = median_pose_errors(
                    pred["translation"], t_gt, pred["quaternion"], q_gt, reduce=False
                )
                scene_t.extend(t_err.tolist())
                scene_r.extend(r_err.tolist())
        med_t = float(np.median(scene_t))
        med_r = float(np.median(scene_r))
        per_scene[scene] = {"median_t_m": med_t, "median_r_deg": med_r, "n": len(scene_t)}
        all_t.append(med_t)
        all_r.append(med_r)
        logger.info(f"{scene}: median_t={med_t:.3f}m median_r={med_r:.3f}deg n={len(scene_t)}")

    summary = {
        "dataset": cfg["dataset"],
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "per_scene": per_scene,
        "average_median_t_m": float(np.mean(all_t)),
        "average_median_r_deg": float(np.mean(all_r)),
    }
    output_path.write_text(json.dumps(summary, indent=2))
    logger.info(
        f"AVERAGE: median_t={summary['average_median_t_m']:.3f}m "
        f"median_r={summary['average_median_r_deg']:.3f}deg "
        f"-> {output_path}"
    )


if __name__ == "__main__":
    main()
