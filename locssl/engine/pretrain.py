"""LocSSL self-supervised pretraining entry point.

This implements Algorithm 1 of the manuscript end-to-end:

1. Sample a batch of unlabeled images and produce two views.
2. Build the global (75%) and local (25%) masks.
3. Forward the **student** with the global mask -> deep & shallow tokens, plus
   reconstructed deep tokens at masked positions.
4. Forward the **teacher** unmasked -> deep & shallow tokens (detached).
5. Project student tokens via :math:`\\pi_l, \\pi_s`.
6. Compute global, local and KoLeo losses; sum into the joint objective.
7. Optimize the student.
8. EMA-update the teacher.

Usage::

    python -m locssl.engine.pretrain \\
        --config configs/pretrain/locssl_vits16.yaml \\
        --output runs/pretrain_vits16
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .. import utils
from ..data import PretrainCorpus, TransformConfig, pretrain_two_view_transform
from ..losses import (
    global_path_loss,
    koleo_loss,
    local_path_loss,
)
from ..models import (
    DeepProjection,
    EMATeacher,
    KoLeoHead,
    MaskReconstruction,
    ShallowProjection,
    ViTConfig,
    ViTStudent,
    build_global_mask,
    build_local_mask,
)
from ._common import CosineWarmupLR, add_common_args, load_yaml_config


@dataclass
class PretrainConfig:
    image_size: int = 256
    backbone: str = "vit_small_patch16_224"
    pretrained: bool = True
    shallow_layer: int = 4
    epochs: int = 100
    warmup_epochs: int = 10
    batch_size: int = 128
    base_lr: float = 1e-4
    min_lr: float = 1e-6
    weight_decay: float = 0.04
    base_ema: float = 0.996
    final_ema: float = 0.999
    global_mask_ratio: float = 0.75
    local_mask_ratio: float = 0.25
    alpha_g: float = 1.0
    beta_g: float = 1.0
    alpha_l: float = 1.0
    beta_l: float = 1.0
    koleo_weight: float = 0.1
    koleo_proj_dim: int = 256
    rgb_roots: list[str] | None = None  # filled from config

    @classmethod
    def from_yaml(cls, payload: dict) -> PretrainConfig:
        return cls(**payload)


class _StudentBundle(nn.Module):
    """All trainable student-side parameters in one module so that the
    optimizer / EMA see a single ``nn.Module``."""

    def __init__(self, cfg: PretrainConfig):
        super().__init__()
        self.encoder = ViTStudent(
            ViTConfig(
                model_name=cfg.backbone,
                img_size=cfg.image_size,
                pretrained=cfg.pretrained,
                shallow_layer=cfg.shallow_layer,
            )
        )
        d = self.encoder.deep_dim
        s = self.encoder.shallow_dim
        self.deep_proj = DeepProjection(d)
        self.shallow_proj = ShallowProjection(s)
        self.reconstructor = MaskReconstruction(d)
        self.koleo_head = KoLeoHead(in_dim=d, out_dim=cfg.koleo_proj_dim)


def _build_dataloader(cfg: PretrainConfig, workers: int) -> DataLoader:
    if not cfg.rgb_roots:
        raise ValueError("config.rgb_roots is empty; specify the unlabeled image roots.")
    transform = pretrain_two_view_transform(TransformConfig(image_size=cfg.image_size))
    dataset = PretrainCorpus(rgb_roots=cfg.rgb_roots, transform=transform)
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=workers > 0,
    )


def _grid_size(image_size: int, patch_size: int = 16) -> tuple[int, int]:
    if image_size % patch_size != 0:
        raise ValueError(f"image_size {image_size} not divisible by patch_size {patch_size}")
    g = image_size // patch_size
    return g, g


def compute_total_loss(
    student: _StudentBundle,
    teacher_encoder: ViTStudent,
    student_view: torch.Tensor,
    teacher_view: torch.Tensor,
    global_mask: torch.Tensor,
    local_mask: torch.Tensor,
    cfg: PretrainConfig,
) -> dict[str, torch.Tensor]:
    # Teacher (unmasked, no grad).
    with torch.no_grad():
        teacher_out = teacher_encoder(teacher_view)
        teacher_deep = teacher_out["deep"].detach()
        teacher_shallow = teacher_out["shallow"].detach()

    # Student (with global mask applied to patch tokens before transformer).
    student_out = student.encoder(student_view, mask=global_mask)
    student_deep = student_out["deep"]
    student_shallow = student_out["shallow"]

    student_deep_proj = student.deep_proj(student_deep)
    student_shallow_proj = student.shallow_proj(student_shallow)
    student_reco = student.reconstructor(student_deep)

    g = global_path_loss(
        teacher_deep=teacher_deep,
        student_deep_projected=student_deep_proj,
        student_reconstruction=student_reco,
        global_mask=global_mask,
        alpha=cfg.alpha_g,
        beta=cfg.beta_g,
    )
    loc = local_path_loss(
        teacher_shallow=teacher_shallow,
        student_shallow_projected=student_shallow_proj,
        local_mask=local_mask,
        alpha=cfg.alpha_l,
        beta=cfg.beta_l,
    )
    z = student.koleo_head(student_deep.mean(dim=1))
    k = koleo_loss(z)

    total = g["loss_global"] + loc["loss_local"] + cfg.koleo_weight * k
    return {
        "loss": total,
        **g,
        **loc,
        "loss_koleo": k,
    }


def main() -> None:
    parser = argparse.ArgumentParser("LocSSL pretraining")
    add_common_args(parser)
    parser.add_argument(
        "--data-root",
        default=None,
        help="Optional shortcut: if set, used as the parent of all rgb_roots in config.",
    )
    args = parser.parse_args()

    raw_cfg = load_yaml_config(args.config)
    cfg = PretrainConfig.from_yaml(raw_cfg)
    if args.data_root and cfg.rgb_roots:
        cfg.rgb_roots = [str(Path(args.data_root) / p) for p in cfg.rgb_roots]

    output_dir = Path(args.output)
    logger = utils.setup_logger(output_dir, name="locssl.pretrain")
    utils.seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    logger.info(f"Pretraining config: {cfg}")
    logger.info(f"Device: {device}")

    loader = _build_dataloader(cfg, workers=args.workers)
    steps_per_epoch = len(loader)
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = steps_per_epoch * cfg.warmup_epochs
    logger.info(f"steps/epoch={steps_per_epoch} total_steps={total_steps} warmup={warmup_steps}")

    student = _StudentBundle(cfg).to(device)
    teacher = EMATeacher(
        student.encoder, base_momentum=cfg.base_ema, final_momentum=cfg.final_ema
    ).to(device)

    optimizer = torch.optim.AdamW(
        student.parameters(), lr=cfg.base_lr, weight_decay=cfg.weight_decay
    )
    scheduler = CosineWarmupLR(
        optimizer,
        base_lr=cfg.base_lr,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        min_lr=cfg.min_lr,
    )

    grid_h, grid_w = _grid_size(cfg.image_size, patch_size=16)
    metrics = utils.MetricTracker(window=50)
    best_loss = float("inf")
    step = 0
    for epoch in range(cfg.epochs):
        student.train()
        for batch in loader:
            student_view = batch["student"].to(device, non_blocking=True)
            teacher_view = batch["teacher"].to(device, non_blocking=True)
            b = student_view.shape[0]
            mask_g = build_global_mask(
                b, grid_h, grid_w, mask_ratio=cfg.global_mask_ratio, device=device
            )
            mask_l = build_local_mask(
                b, grid_h, grid_w, mask_ratio=cfg.local_mask_ratio, device=device
            )

            scheduler.step(step)
            losses = compute_total_loss(
                student=student,
                teacher_encoder=teacher.teacher,
                student_view=student_view,
                teacher_view=teacher_view,
                global_mask=mask_g,
                local_mask=mask_l,
                cfg=cfg,
            )
            optimizer.zero_grad(set_to_none=True)
            losses["loss"].backward()
            optimizer.step()
            momentum = teacher.update(student.encoder, step=step, total_steps=total_steps)

            metrics.update(
                lr=scheduler.last_lr,
                ema=momentum,
                **{k: v for k, v in losses.items()},
            )
            if step % 50 == 0:
                logger.info(
                    f"epoch={epoch} step={step}/{total_steps} {metrics.format(['loss', 'loss_g_con', 'loss_g_rec', 'loss_loc_feat', 'loss_loc_rel', 'loss_koleo', 'lr', 'ema'])}"
                )
            step += 1

        # End-of-epoch checkpointing.
        avg_loss = metrics.meters["loss"].avg
        logger.info(f"epoch={epoch} avg_loss={avg_loss:.4f}")
        utils.save_checkpoint(
            {
                "epoch": epoch,
                "step": step,
                "config": cfg.__dict__,
                "encoder": student.encoder.state_dict(),
                "deep_proj": student.deep_proj.state_dict(),
                "shallow_proj": student.shallow_proj.state_dict(),
                "reconstructor": student.reconstructor.state_dict(),
                "koleo_head": student.koleo_head.state_dict(),
                "teacher": teacher.teacher.state_dict(),
            },
            output_dir,
            name=f"checkpoint_epoch{epoch:03d}.pth",
        )
        if avg_loss < best_loss:
            best_loss = avg_loss
            utils.save_checkpoint(
                {
                    "epoch": epoch,
                    "config": cfg.__dict__,
                    "encoder": student.encoder.state_dict(),
                    "teacher": teacher.teacher.state_dict(),
                    "loss": avg_loss,
                },
                output_dir,
                name="checkpoint_best.pth",
            )
            logger.info(f"new best avg_loss={best_loss:.4f} saved.")


if __name__ == "__main__":
    main()
