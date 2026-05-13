"""Exponential-moving-average (EMA) teacher.

Implements equations (8)-(9) of the LocSSL manuscript:

- :math:`\\theta_T^{(t)} = \\tau(t)\\theta_T^{(t-1)} + (1-\\tau(t))\\theta_S^{(t)}`,
- :math:`\\tau(t) = \\tau_1 - (\\tau_1 - \\tau_0)\\frac{1+\\cos(\\pi t / T_{\\max})}{2}`.

The teacher is created by deep-copying the student and is held in
``eval`` mode with all parameters set to ``requires_grad = False``. Targets
are detached from gradient computation by callers before being fed into the
loss.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable

import torch
import torch.nn as nn


def cosine_momentum_schedule(
    step: int,
    total_steps: int,
    base: float = 0.996,
    final: float = 0.999,
) -> float:
    """Cosine schedule for EMA momentum, going from ``base`` to ``final``.

    Note that ``step`` should be the *current* iteration index (0-based) and
    ``total_steps`` should be the total number of optimizer steps over the
    full pretraining run. Manuscript: τ_0 = 0.996, τ_1 = 0.999.
    """
    if total_steps <= 1:
        return float(final)
    if step >= total_steps:
        return float(final)
    if step <= 0:
        return float(base)
    progress = step / max(1, total_steps - 1)
    return float(final - (final - base) * 0.5 * (1.0 + math.cos(math.pi * progress)))


class EMATeacher(nn.Module):
    """Wrap a student module and maintain an EMA copy of its parameters.

    The teacher is built by ``copy.deepcopy(student)`` so it starts identical
    to the student (line: "Initialize the teacher parameters with the
    student parameters" in Algorithm 1 of the manuscript).
    """

    def __init__(
        self,
        student: nn.Module,
        base_momentum: float = 0.996,
        final_momentum: float = 0.999,
    ):
        super().__init__()
        self.teacher = copy.deepcopy(student)
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.base_momentum = base_momentum
        self.final_momentum = final_momentum

    def momentum(self, step: int, total_steps: int) -> float:
        return cosine_momentum_schedule(step, total_steps, self.base_momentum, self.final_momentum)

    @torch.no_grad()
    def update(self, student: nn.Module, step: int, total_steps: int) -> float:
        """In-place EMA update; returns the momentum value used."""
        m = self.momentum(step, total_steps)
        for p_t, p_s in _zip_strict(self.teacher.parameters(), student.parameters()):
            p_t.data.mul_(m).add_(p_s.data, alpha=1.0 - m)
        for b_t, b_s in _zip_strict(self.teacher.buffers(), student.buffers()):
            # Buffers (e.g. BN running stats) are copied directly so they
            # track the student's most recent estimates.
            b_t.data.copy_(b_s.data)
        return m

    def forward(self, *args, **kwargs):  # pragma: no cover - thin pass-through
        with torch.no_grad():
            return self.teacher(*args, **kwargs)


def _zip_strict(a: Iterable, b: Iterable):
    a = list(a)
    b = list(b)
    if len(a) != len(b):
        raise RuntimeError(f"Mismatched parameter/buffer counts: {len(a)} vs {len(b)}")
    return zip(a, b, strict=True)
