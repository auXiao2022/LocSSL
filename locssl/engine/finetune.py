"""Pose-regression fine-tuning entry point.

Loads a LocSSL-pretrained encoder, attaches the two-layer MLP pose head
(translation + unit-quaternion), and fine-tunes end-to-end with AdamW +
cosine LR for the configured number of epochs.

Supports per-scene (7-Scenes, RIO10) or per-sequence (RobotCar) fine-tuning
according to the YAML config.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader

from .. import utils
from ..data import (
    TransformConfig,
    finetune_eval_transform,
    finetune_train_transform,
    get_rio10_dataset,
    get_robotcar_dataset,
    get_seven_scenes_dataset,
)
from ..losses import pose_loss
from ..models import PoseHead, ViTConfig, ViTStudent
from ._common import CosineWarmupLR, add_common_args, load_yaml_config


@dataclass
class FinetuneConfig:
    dataset: str  # one of "7scenes", "rio10", "robotcar"
    data_root: str
    scenes: list[str]
    image_size: int = 256
    backbone: str = "vit_small_patch16_224"
    shallow_layer: int = 4
    hidden_dim: int = 1024
    epochs: int = 200
    warmup_epochs: int = 5
    batch_size: int = 64
    base_lr: float = 5e-5
    min_lr: float = 1e-7
    weight_decay: float = 0.05
    rotation_weight: float = 1.0
    label_fraction: float = 1.0  # 1.0 = full labels; <1.0 for label-efficiency runs
    label_seed: int = 0

    @classmethod
    def from_yaml(cls, payload: dict) -> FinetuneConfig:
        return cls(**payload)


def _scene_dataset_factory(name: str):
    return {
        "7scenes": get_seven_scenes_dataset,
        "rio10": get_rio10_dataset,
        "robotcar": get_robotcar_dataset,
    }[name]


def _build_datasets(cfg: FinetuneConfig):
    train_tf = finetune_train_transform(TransformConfig(image_size=cfg.image_size))
    eval_tf = finetune_eval_transform(TransformConfig(image_size=cfg.image_size))
    factory = _scene_dataset_factory(cfg.dataset)

    train_parts = []
    for scene in cfg.scenes:
        ds = factory(cfg.data_root, scene, split="train", transform=train_tf)
        if cfg.label_fraction < 1.0:
            n_keep = max(1, int(len(ds) * cfg.label_fraction))
            g = torch.Generator().manual_seed(cfg.label_seed)
            perm = torch.randperm(len(ds), generator=g).tolist()[:n_keep]
            ds = torch.utils.data.Subset(ds, perm)
        train_parts.append(ds)
    train_set = ConcatDataset(train_parts) if len(train_parts) > 1 else train_parts[0]

    test_parts = []
    for scene in cfg.scenes:
        test_parts.append(
            factory(cfg.data_root, scene, split="test", transform=eval_tf, return_pose_matrix=True)
        )
    test_set = ConcatDataset(test_parts) if len(test_parts) > 1 else test_parts[0]
    return train_set, test_set


class _PoseModel(nn.Module):
    def __init__(self, cfg: FinetuneConfig):
        super().__init__()
        self.encoder = ViTStudent(
            ViTConfig(
                model_name=cfg.backbone,
                img_size=cfg.image_size,
                pretrained=False,  # weights are loaded from the pretrained checkpoint
                shallow_layer=cfg.shallow_layer,
            )
        )
        self.head = PoseHead(in_dim=self.encoder.deep_dim, hidden_dim=cfg.hidden_dim)

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.encoder(image)
        feat = out["deep"].mean(dim=1)
        return self.head(feat)


def _load_pretrained_encoder(model: _PoseModel, ckpt_path: str | Path, logger) -> None:
    state = utils.load_checkpoint(ckpt_path)
    enc_state = state.get("encoder", state)
    missing, unexpected = model.encoder.load_state_dict(enc_state, strict=False)
    if missing:
        logger.info(f"encoder missing keys: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    if unexpected:
        logger.info(
            f"encoder unexpected keys: {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}"
        )


def main() -> None:
    parser = argparse.ArgumentParser("LocSSL fine-tuning")
    add_common_args(parser)
    parser.add_argument(
        "--pretrained", required=True, help="Path to pretrained encoder checkpoint."
    )
    args = parser.parse_args()

    cfg = FinetuneConfig.from_yaml(load_yaml_config(args.config))
    output_dir = Path(args.output)
    logger = utils.setup_logger(output_dir, name="locssl.finetune")
    utils.seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    logger.info(f"Finetune config: {cfg}")

    train_set, test_set = _build_datasets(cfg)
    logger.info(f"train={len(train_set)} test={len(test_set)}")
    train_loader = DataLoader(
        train_set,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.workers > 0,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    model = _PoseModel(cfg).to(device)
    _load_pretrained_encoder(model, args.pretrained, logger)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.base_lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = steps_per_epoch * cfg.warmup_epochs
    scheduler = CosineWarmupLR(
        optimizer,
        base_lr=cfg.base_lr,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        min_lr=cfg.min_lr,
    )

    metrics = utils.MetricTracker(window=50)
    best_t_err = float("inf")
    step = 0
    for epoch in range(cfg.epochs):
        model.train()
        for batch in train_loader:
            image = batch["image"].to(device, non_blocking=True)
            t_gt = batch["translation"].to(device, non_blocking=True)
            q_gt = batch["quaternion"].to(device, non_blocking=True)

            scheduler.step(step)
            pred = model(image)
            losses = pose_loss(
                pred["translation"],
                t_gt,
                pred["quaternion"],
                q_gt,
                rotation_weight=cfg.rotation_weight,
            )
            optimizer.zero_grad(set_to_none=True)
            losses["loss_pose"].backward()
            optimizer.step()
            metrics.update(lr=scheduler.last_lr, **losses)
            if step % 50 == 0:
                logger.info(
                    f"epoch={epoch} step={step}/{total_steps} {metrics.format(['loss_pose', 'loss_t', 'loss_q', 'lr'])}"
                )
            step += 1

        # Periodic evaluation (every 10 epochs and at the end).
        if (epoch + 1) % 10 == 0 or epoch == cfg.epochs - 1:
            t_err, r_err = _evaluate(model, test_loader, device)
            logger.info(f"epoch={epoch} eval median t_err={t_err:.3f}m r_err={r_err:.3f}deg")
            if t_err < best_t_err:
                best_t_err = t_err
                utils.save_checkpoint(
                    {
                        "epoch": epoch,
                        "config": cfg.__dict__,
                        "encoder": model.encoder.state_dict(),
                        "pose_head": model.head.state_dict(),
                        "median_t_err": t_err,
                        "median_r_err": r_err,
                    },
                    output_dir,
                    name="checkpoint_best.pth",
                )

        utils.save_checkpoint(
            {
                "epoch": epoch,
                "config": cfg.__dict__,
                "encoder": model.encoder.state_dict(),
                "pose_head": model.head.state_dict(),
            },
            output_dir,
            name="checkpoint_last.pth",
        )


def _evaluate(model, loader, device) -> tuple[float, float]:
    """Median translation (m) and rotation (deg) error over a dataset."""
    from .evaluate import median_pose_errors  # local import to avoid cycle at module load

    model.eval()
    t_errs: list[float] = []
    r_errs: list[float] = []
    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device, non_blocking=True)
            t_gt = batch["translation"].to(device, non_blocking=True)
            q_gt = batch["quaternion"].to(device, non_blocking=True)
            pred = model(image)
            t_err, r_err = median_pose_errors(
                pred["translation"], t_gt, pred["quaternion"], q_gt, reduce=False
            )
            t_errs.extend(t_err.tolist())
            r_errs.extend(r_err.tolist())
    import numpy as np

    return float(np.median(t_errs)), float(np.median(r_errs))


if __name__ == "__main__":
    main()
