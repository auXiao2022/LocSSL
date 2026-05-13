"""KoLeo (Kozachenko-Leonenko) regularization, Eq. L_KoLeo.

For a mini-batch of ``B`` student image embeddings :math:`\\{\\hat z_i\\}`
normalized on the unit sphere, KoLeo encourages large nearest-neighbour
distances:

.. math::

    j(i) = \\arg\\max_{j \\neq i} \\langle \\hat z_i, \\hat z_j \\rangle,\\quad
    d_i = \\| \\hat z_i - \\hat z_{j(i)} \\|_2,\\quad
    \\mathcal{L}_{\\mathrm{KoLeo}} = - \\frac{1}{B} \\sum_{i=1}^{B} \\log(d_i + \\varepsilon).

Minimizing this term pushes nearest neighbours apart and reduces collapse.
"""

from __future__ import annotations

import torch


_EPS = 1e-6


def koleo_loss(z: torch.Tensor, eps: float = _EPS) -> torch.Tensor:
    """KoLeo regularizer for a batch of unit-norm embeddings.

    Args:
        z: ``(B, D)`` tensor; **assumed L2-normalized** by the caller (e.g.
            :class:`locssl.models.KoLeoHead`). For ``B < 2`` returns 0.
        eps: Small constant for numerical stability inside the log.

    Returns:
        Scalar tensor.
    """
    if z.dim() != 2:
        raise ValueError(f"expected (B, D), got {tuple(z.shape)}")
    b = z.shape[0]
    if b < 2:
        return z.new_zeros(())

    # Pairwise cosine similarity. Self-similarity = 1; mask diagonal.
    sim = z @ z.t()  # (B, B)
    diag_mask = torch.eye(b, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(diag_mask, float("-inf"))

    nn_idx = sim.argmax(dim=1)
    nn_z = z[nn_idx]
    d = (z - nn_z).pow(2).sum(dim=-1).clamp_min(0.0).sqrt()
    return -(torch.log(d + eps)).mean()
