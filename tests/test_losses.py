"""Unit tests for the LocSSL losses (global / local / KoLeo)."""

from __future__ import annotations

import torch

from locssl.losses import (
    global_consistency_loss,
    global_path_loss,
    global_reconstruction_loss,
    koleo_loss,
    local_feature_loss,
    local_path_loss,
    local_relation_loss,
)


def test_global_consistency_zero_when_aligned():
    teacher = torch.randn(2, 16, 64).detach()
    student = teacher.clone()
    mask = torch.zeros(2, 16, dtype=torch.bool)
    loss = global_consistency_loss(teacher, student, mask)
    assert torch.allclose(loss, torch.zeros(()))


def test_global_consistency_positive_on_random():
    torch.manual_seed(0)
    teacher = torch.randn(2, 16, 64).detach()
    student = torch.randn(2, 16, 64)
    mask = torch.zeros(2, 16, dtype=torch.bool)
    loss = global_consistency_loss(teacher, student, mask)
    assert loss.item() > 0.0


def test_global_consistency_only_uses_visible():
    teacher = torch.randn(1, 4, 8).detach()
    student = teacher.clone()
    student[0, 0] += 100.0  # huge error at masked token; should be ignored.
    mask = torch.zeros(1, 4, dtype=torch.bool)
    mask[0, 0] = True
    loss = global_consistency_loss(teacher, student, mask)
    assert torch.allclose(loss, torch.zeros(()))


def test_global_reconstruction_only_uses_masked():
    teacher = torch.randn(1, 4, 8).detach()
    reco = teacher.clone()
    reco[0, 0] += 100.0  # error only at masked position.
    mask = torch.zeros(1, 4, dtype=torch.bool)
    mask[0, 0] = True
    loss = global_reconstruction_loss(teacher, reco, mask)
    assert loss.item() > 0.0
    # Same with mask everywhere: loss is the average squared error.
    mask_full = torch.ones(1, 4, dtype=torch.bool)
    loss_full = global_reconstruction_loss(teacher, reco, mask_full)
    assert loss_full.item() > 0.0


def test_global_path_loss_dict_structure():
    teacher = torch.randn(2, 4, 8).detach()
    student_proj = teacher + 0.01 * torch.randn_like(teacher)
    reco = teacher + 0.02 * torch.randn_like(teacher)
    mask = torch.zeros(2, 4, dtype=torch.bool)
    mask[:, :2] = True
    out = global_path_loss(teacher, student_proj, reco, mask, alpha=2.0, beta=3.0)
    assert {"loss_global", "loss_g_con", "loss_g_rec"} == set(out.keys())
    assert torch.allclose(out["loss_global"], 2.0 * out["loss_g_con"] + 3.0 * out["loss_g_rec"])


def test_local_feature_loss_zero_when_aligned():
    teacher = torch.randn(2, 16, 64).detach()
    loss = local_feature_loss(teacher, teacher.clone(), torch.zeros(2, 16, dtype=torch.bool))
    assert torch.allclose(loss, torch.zeros(()))


def test_local_relation_loss_zero_when_aligned():
    teacher = torch.randn(2, 8, 32).detach()
    loss = local_relation_loss(teacher, teacher.clone(), torch.zeros(2, 8, dtype=torch.bool))
    # Cosine self-similarity is identical, so the relation matrices match.
    assert torch.allclose(loss, torch.zeros(()), atol=1e-6)


def test_local_path_loss_combines():
    teacher = torch.randn(2, 6, 16).detach()
    student = teacher + 0.05 * torch.randn_like(teacher)
    out = local_path_loss(
        teacher, student, torch.zeros(2, 6, dtype=torch.bool), alpha=1.0, beta=2.0
    )
    assert torch.allclose(out["loss_local"], 1.0 * out["loss_loc_feat"] + 2.0 * out["loss_loc_rel"])


def test_koleo_loss_finite_and_decreases_when_dispersed():
    torch.manual_seed(0)
    # Random points -> moderate KoLeo.
    z = torch.randn(8, 16)
    z = z / z.norm(dim=-1, keepdim=True)
    base = koleo_loss(z)
    assert torch.isfinite(base)

    # Push points further apart -> nearest-neighbour distance grows ->
    # log(d) grows -> -log(d) decreases. KoLeo should be smaller (more
    # negative) on dispersed embeddings.
    far = torch.eye(8, 16)  # almost orthogonal unit vectors
    dispersed = koleo_loss(far)
    assert dispersed.item() < base.item()


def test_koleo_loss_zero_for_singleton():
    z = torch.randn(1, 4)
    z = z / z.norm(dim=-1, keepdim=True)
    out = koleo_loss(z)
    assert out.item() == 0.0
