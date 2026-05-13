"""Unit tests for the pose head and pose loss."""

from __future__ import annotations

import torch

from locssl.losses import pose_loss, quaternion_loss
from locssl.models import PoseHead


def test_pose_head_shapes():
    head = PoseHead(in_dim=384, hidden_dim=1024)
    feat = torch.randn(5, 384)
    out = head(feat)
    assert out["translation"].shape == (5, 3)
    assert out["quaternion"].shape == (5, 4)


def test_pose_head_quaternion_unit_norm():
    head = PoseHead(in_dim=64, hidden_dim=128)
    feat = torch.randn(7, 64)
    q = head(feat)["quaternion"]
    norms = q.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6)


def test_quaternion_loss_antipodal_invariance():
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    q_neg = -q
    same = quaternion_loss(q, q.clone())
    flipped = quaternion_loss(q, q_neg)
    # The antipodal-aware L1 quaternion loss should be equally zero.
    assert torch.allclose(same, torch.zeros(()))
    assert torch.allclose(flipped, torch.zeros(()))


def test_pose_loss_keys_and_combination():
    t_pred = torch.randn(3, 3)
    t_gt = torch.randn(3, 3)
    q_pred = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3)
    q_gt = torch.tensor([[0.5**0.5, 0.5**0.5, 0.0, 0.0]] * 3)
    out = pose_loss(t_pred, t_gt, q_pred, q_gt, rotation_weight=0.5)
    assert {"loss_pose", "loss_t", "loss_q"} == set(out.keys())
    assert torch.allclose(out["loss_pose"], out["loss_t"] + 0.5 * out["loss_q"])
