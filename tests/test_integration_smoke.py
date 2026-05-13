"""End-to-end smoke test of the pretraining and finetuning forward + backward.

Uses a tiny ViT-S/16 instance with ``pretrained=False`` and a tiny image
size so it runs in seconds on CPU. Skips the timm pretrained download so
the test is fully offline-friendly.
"""

from __future__ import annotations

import torch

from locssl.engine.pretrain import PretrainConfig, _StudentBundle, compute_total_loss
from locssl.models import EMATeacher, build_global_mask, build_local_mask


def _tiny_cfg() -> PretrainConfig:
    return PretrainConfig(
        image_size=64,
        backbone="vit_small_patch16_224",
        pretrained=False,
        shallow_layer=2,
        epochs=1,
        warmup_epochs=0,
        batch_size=2,
        rgb_roots=["__unused__"],  # not used; we manually feed batches.
    )


def test_pretrain_forward_backward_step():
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    student = _StudentBundle(cfg)
    teacher = EMATeacher(student.encoder, base_momentum=cfg.base_ema, final_momentum=cfg.final_ema)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-4, weight_decay=0.04)

    student_view = torch.rand(2, 3, 64, 64)
    teacher_view = torch.rand(2, 3, 64, 64)
    grid = 64 // 16  # = 4
    mask_g = build_global_mask(2, grid, grid, mask_ratio=0.75)
    mask_l = build_local_mask(2, grid, grid, mask_ratio=0.25)

    losses = compute_total_loss(
        student=student,
        teacher_encoder=teacher.teacher,
        student_view=student_view,
        teacher_view=teacher_view,
        global_mask=mask_g,
        local_mask=mask_l,
        cfg=cfg,
    )
    assert torch.isfinite(losses["loss"]), losses
    optimizer.zero_grad(set_to_none=True)
    losses["loss"].backward()
    optimizer.step()
    momentum = teacher.update(student.encoder, step=0, total_steps=10)
    assert 0.99 <= momentum <= 1.0


def test_finetune_forward_backward_step():
    from locssl.engine.finetune import FinetuneConfig, _PoseModel

    cfg = FinetuneConfig(
        dataset="7scenes",
        data_root="datasets/7scenes",
        scenes=["chess"],
        image_size=64,
        backbone="vit_small_patch16_224",
        shallow_layer=2,
        hidden_dim=128,
        epochs=1,
    )
    model = _PoseModel(cfg)
    image = torch.rand(2, 3, 64, 64)
    out = model(image)
    assert out["translation"].shape == (2, 3)
    assert out["quaternion"].shape == (2, 4)
    norms = out["quaternion"].norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    # Backprop a synthetic pose loss.
    from locssl.losses import pose_loss

    losses = pose_loss(
        out["translation"],
        torch.zeros(2, 3),
        out["quaternion"],
        torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2),
    )
    losses["loss_pose"].backward()
