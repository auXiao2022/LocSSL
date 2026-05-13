"""Supervised pose-regression losses used in the fine-tuning stage.

We use the standard PoseNet/AtLoc-style L1 loss with separately weighted
translation and rotation terms:

.. math::

    \\mathcal{L}_{pose}(t, t^*, q, q^*) =
        \\| t - t^* \\|_1 + \\gamma \\, \\| q - q^* \\|_1,

with ``q`` and ``q^*`` both L2-normalized unit quaternions. The double-cover
of ``SO(3)`` is handled by taking ``min(||q - q^*||, ||q + q^*||)`` to make
the loss continuous around the antipodal solution.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def quaternion_loss(q_pred: torch.Tensor, q_gt: torch.Tensor) -> torch.Tensor:
    """L1 quaternion distance, antipodal-aware. Inputs must be unit quaternions."""
    diff_pos = (q_pred - q_gt).abs().sum(dim=-1)
    diff_neg = (q_pred + q_gt).abs().sum(dim=-1)
    return torch.minimum(diff_pos, diff_neg).mean()


def translation_loss(t_pred: torch.Tensor, t_gt: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(t_pred, t_gt)


def pose_loss(
    t_pred: torch.Tensor,
    t_gt: torch.Tensor,
    q_pred: torch.Tensor,
    q_gt: torch.Tensor,
    rotation_weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    t_loss = translation_loss(t_pred, t_gt)
    q_loss = quaternion_loss(q_pred, q_gt)
    total = t_loss + rotation_weight * q_loss
    return {"loss_pose": total, "loss_t": t_loss, "loss_q": q_loss}
