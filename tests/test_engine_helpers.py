"""Lightweight tests for engine helpers (do not require GPU or datasets)."""

from __future__ import annotations

import torch

from locssl.engine._common import CosineWarmupLR
from locssl.engine.evaluate import median_pose_errors, quat_angle_error


class _DummyOpt:
    def __init__(self, lr: float):
        self.param_groups = [{"lr": lr}]


def test_cosine_warmup_endpoints():
    opt = _DummyOpt(lr=0.0)
    sched = CosineWarmupLR(opt, base_lr=1.0, warmup_steps=10, total_steps=110, min_lr=0.0)
    sched.step(0)
    assert opt.param_groups[0]["lr"] > 0.0
    sched.step(9)
    assert abs(opt.param_groups[0]["lr"] - 1.0) < 1e-6
    sched.step(110)
    assert abs(opt.param_groups[0]["lr"] - 0.0) < 1e-6


def test_quat_angle_error_zero_for_identical():
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    err = quat_angle_error(q, q.clone())
    assert torch.allclose(err, torch.zeros(1), atol=1e-3)


def test_median_pose_errors_reductions():
    # Use an odd count so that torch.median returns an unambiguous middle value.
    t_pred = torch.zeros(5, 3)
    t_gt = torch.tensor(
        [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0], [5.0, 0.0, 0.0]]
    )
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 5)
    med_t, med_r = median_pose_errors(t_pred, t_gt, q, q.clone(), reduce=True)
    assert abs(med_t.item() - 3.0) < 1e-4
    assert abs(med_r.item()) < 1e-3
