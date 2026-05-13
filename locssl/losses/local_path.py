"""Local geometric path losses.

- Shallow feature alignment on visible tokens (Eq. L_loc,feat):

  .. math::

      \\mathcal{L}_{loc,feat}^{s} = \\frac{\\sum_p (1-M_p^{loc})\\| F_{s,p}^T - \\tilde F_{s,p}^S \\|_2^2}
                                         {\\sum_p (1-M_p^{loc}) + \\varepsilon}.

- Relation-matrix consistency over visible token *pairs* (Eq. L_loc,rel):

  .. math::

      \\mathcal{L}_{loc,rel}^{s} = \\frac{\\sum_{p,q}(1-M_p^{loc})(1-M_q^{loc})\\big(C_{s,pq}^{T}-C_{s,pq}^{S}\\big)^2}
                                          {\\sum_{p,q}(1-M_p^{loc})(1-M_q^{loc}) + \\varepsilon},

  where :math:`C_{s,pq} = \\langle f_{s,p}, f_{s,q} \\rangle` with each
  :math:`f_{s,p}` L2-normalized so the relation matrix is a cosine
  similarity (numerically stable and scale-free).

- Combined local objective (Eq. L_loc):

  .. math::

      \\mathcal{L}_{loc}^{s} = \\alpha_l \\mathcal{L}_{loc,feat}^{s} + \\beta_l \\mathcal{L}_{loc,rel}^{s}.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


_EPS = 1e-6


def _squared_error_per_token(target: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    return (target - pred).pow(2).sum(dim=-1)


def local_feature_loss(
    teacher_shallow: torch.Tensor,
    student_shallow_projected: torch.Tensor,
    local_mask: torch.Tensor,
) -> torch.Tensor:
    """Eq. L_loc,feat."""
    if teacher_shallow.requires_grad:
        raise RuntimeError("teacher_shallow must be detached before being used as a target.")
    err = _squared_error_per_token(teacher_shallow, student_shallow_projected)
    visible = (~local_mask).float()
    num = (err * visible).sum()
    den = visible.sum() + _EPS
    return num / den


def _relation_matrix(features: torch.Tensor) -> torch.Tensor:
    """Compute the (cosine) token-relation matrix of shape ``(B, P, P)``."""
    f = F.normalize(features, p=2, dim=-1, eps=1e-8)
    return torch.bmm(f, f.transpose(1, 2))


def local_relation_loss(
    teacher_shallow: torch.Tensor,
    student_shallow_projected: torch.Tensor,
    local_mask: torch.Tensor,
) -> torch.Tensor:
    """Eq. L_loc,rel."""
    if teacher_shallow.requires_grad:
        raise RuntimeError("teacher_shallow must be detached before being used as a target.")
    c_t = _relation_matrix(teacher_shallow)
    c_s = _relation_matrix(student_shallow_projected)
    visible = (~local_mask).float()  # (B, P)
    pair_w = visible.unsqueeze(2) * visible.unsqueeze(1)  # (B, P, P)
    err = (c_t - c_s).pow(2)
    num = (err * pair_w).sum()
    den = pair_w.sum() + _EPS
    return num / den


def local_path_loss(
    teacher_shallow: torch.Tensor,
    student_shallow_projected: torch.Tensor,
    local_mask: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Eq. L_loc = α_l * L_loc,feat + β_l * L_loc,rel."""
    feat = local_feature_loss(teacher_shallow, student_shallow_projected, local_mask)
    rel = local_relation_loss(teacher_shallow, student_shallow_projected, local_mask)
    total = alpha * feat + beta * rel
    return {"loss_local": total, "loss_loc_feat": feat, "loss_loc_rel": rel}
