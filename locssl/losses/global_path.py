"""Global semantic path losses (Section 'Loss Functions' of the manuscript).

Two complementary losses are computed on deep tokens:

- Visible-token consistency (Eq. L_g,con):

  .. math::

      \\mathcal{L}_{g,con}^{l} = \\frac{\\sum_{p}(1-M_p^g)\\| F_{l,p}^T - \\tilde F_{l,p}^S \\|_2^2}
                                       {\\sum_{p}(1-M_p^g) + \\varepsilon}.

- Masked-token reconstruction (Eq. L_g,rec):

  .. math::

      \\mathcal{L}_{g,rec}^{l} = \\frac{\\sum_{p} M_p^g \\| F_{l,p}^T - R_{l,p}^S \\|_2^2}
                                       {\\sum_{p} M_p^g + \\varepsilon}.

- Combined global objective (Eq. L_g):

  .. math::  \\mathcal{L}_g^l = \\alpha_g \\mathcal{L}_{g,con}^l + \\beta_g \\mathcal{L}_{g,rec}^l.

All tensors are token-wise: ``(B, P, D_l)``. Masks are ``(B, P)`` bool, with
``True`` for masked tokens.
"""

from __future__ import annotations

import torch

_EPS = 1e-6


def _squared_error_per_token(target: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    """Return per-token L2 squared error of shape ``(B, P)``."""
    if target.shape != pred.shape:
        raise ValueError(
            f"shape mismatch: target {tuple(target.shape)} vs pred {tuple(pred.shape)}"
        )
    return (target - pred).pow(2).sum(dim=-1)


def global_consistency_loss(
    teacher_deep: torch.Tensor,
    student_deep_projected: torch.Tensor,
    global_mask: torch.Tensor,
) -> torch.Tensor:
    """Eq. L_g,con. Detach the teacher tensor before passing it in."""
    if teacher_deep.requires_grad:
        raise RuntimeError("teacher_deep must be detached before being used as a target.")
    err = _squared_error_per_token(teacher_deep, student_deep_projected)
    visible = (~global_mask).float()
    num = (err * visible).sum()
    den = visible.sum() + _EPS
    return num / den


def global_reconstruction_loss(
    teacher_deep: torch.Tensor,
    student_reconstruction: torch.Tensor,
    global_mask: torch.Tensor,
) -> torch.Tensor:
    """Eq. L_g,rec."""
    if teacher_deep.requires_grad:
        raise RuntimeError("teacher_deep must be detached before being used as a target.")
    err = _squared_error_per_token(teacher_deep, student_reconstruction)
    masked = global_mask.float()
    num = (err * masked).sum()
    den = masked.sum() + _EPS
    return num / den


def global_path_loss(
    teacher_deep: torch.Tensor,
    student_deep_projected: torch.Tensor,
    student_reconstruction: torch.Tensor,
    global_mask: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Eq. L_g = α_g * L_g,con + β_g * L_g,rec."""
    con = global_consistency_loss(teacher_deep, student_deep_projected, global_mask)
    rec = global_reconstruction_loss(teacher_deep, student_reconstruction, global_mask)
    total = alpha * con + beta * rec
    return {"loss_global": total, "loss_g_con": con, "loss_g_rec": rec}
