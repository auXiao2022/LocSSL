"""Unit tests for :mod:`locssl.models.teacher`."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from locssl.models.teacher import EMATeacher, cosine_momentum_schedule


def test_cosine_momentum_endpoints_and_monotonicity():
    base, final = 0.996, 0.999
    total = 1000
    values = [cosine_momentum_schedule(t, total, base, final) for t in range(total)]
    assert math.isclose(values[0], base, abs_tol=1e-9)
    assert math.isclose(values[-1], final, abs_tol=1e-3)
    # Cosine schedule from base to final is monotonically increasing.
    for a, b in zip(values, values[1:], strict=True):
        assert b + 1e-9 >= a, "cosine momentum schedule must be non-decreasing"


def test_ema_update_initially_matches_student():
    student = nn.Linear(8, 4)
    teacher = EMATeacher(student, base_momentum=0.0, final_momentum=0.0)
    # With m=0, teacher should follow student exactly after one update.
    with torch.no_grad():
        for p in student.parameters():
            p.add_(torch.randn_like(p))
    teacher.update(student, step=0, total_steps=100)
    for p_t, p_s in zip(teacher.teacher.parameters(), student.parameters(), strict=True):
        assert torch.allclose(p_t, p_s)


def test_ema_update_with_momentum_blends():
    torch.manual_seed(0)
    student = nn.Linear(4, 2)
    teacher = EMATeacher(student, base_momentum=0.5, final_momentum=0.5)
    # Snapshot teacher and student before the update.
    t_before = [p.clone() for p in teacher.teacher.parameters()]
    with torch.no_grad():
        for p in student.parameters():
            p.add_(1.0)
    teacher.update(student, step=0, total_steps=2)  # momentum returns base = 0.5
    for p_t, p_s, p_t0 in zip(
        teacher.teacher.parameters(), student.parameters(), t_before, strict=True
    ):
        expected = 0.5 * p_t0 + 0.5 * p_s
        assert torch.allclose(p_t, expected)
