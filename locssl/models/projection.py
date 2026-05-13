"""Projection heads used by the LocSSL pretraining objectives.

- :class:`DeepProjection` implements the learnable projection
  :math:`\\pi_l(\\cdot)` that maps deep student tokens into the teacher
  feature space (Eq. on student/teacher feature alignment in the manuscript).
- :class:`ShallowProjection` is the analogous projection :math:`\\pi_s(\\cdot)`
  for shallow tokens.
- :class:`MaskReconstruction` is a small Transformer-block-free predictor
  that produces the masked-token reconstruction
  :math:`\\mathbf{R}_l^S` from masked student deep tokens.
- :class:`KoLeoHead` is the projection ``q(\\cdot)`` used before the KoLeo
  regularization on student image embeddings.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _mlp(in_dim: int, hidden_dim: int, out_dim: int, n_layers: int = 2) -> nn.Sequential:
    """Build a simple MLP with GELU activations and final linear layer."""
    if n_layers < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}")
    layers: list[nn.Module] = []
    last = in_dim
    for i in range(n_layers - 1):
        layers.append(nn.Linear(last, hidden_dim))
        layers.append(nn.GELU())
        last = hidden_dim
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class DeepProjection(nn.Module):
    """Learnable projection :math:`\\pi_l: \\mathbb{R}^{D_l}\\to\\mathbb{R}^{D_l}` (token-wise)."""

    def __init__(self, dim: int, hidden_dim: int | None = None, n_layers: int = 2):
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim or dim
        self.proj = _mlp(dim, self.hidden_dim, dim, n_layers=n_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, P, D_l) -> (B, P, D_l) by token-wise MLP application.
        return self.proj(x)


class ShallowProjection(nn.Module):
    """Learnable projection :math:`\\pi_s` for shallow tokens."""

    def __init__(self, dim: int, hidden_dim: int | None = None, n_layers: int = 2):
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim or dim
        self.proj = _mlp(dim, self.hidden_dim, dim, n_layers=n_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class MaskReconstruction(nn.Module):
    """Predicts teacher-space deep features at masked positions.

    Unlike a full transformer decoder, this is a token-wise MLP applied on
    the masked student deep tokens. The simplicity is intentional and matches
    the "reconstruction in teacher feature space" formulation of the
    manuscript (the heavy lifting is already done by the student backbone).
    """

    def __init__(self, dim: int, hidden_dim: int | None = None, n_layers: int = 2):
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim or dim
        self.proj = _mlp(dim, self.hidden_dim, dim, n_layers=n_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class KoLeoHead(nn.Module):
    """Projection ``q(·)`` used to map averaged student deep tokens to a
    low-dimensional unit-sphere embedding for the KoLeo regularizer.

    Following DINOv2, we use a small MLP and L2 normalize the output.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 1024, out_dim: int = 256, n_layers: int = 2):
        super().__init__()
        self.proj = _mlp(in_dim, hidden_dim, out_dim, n_layers=n_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, D_l) averaged deep tokens.
        z = self.proj(x)
        z = nn.functional.normalize(z, p=2, dim=-1, eps=1e-8)
        return z
