"""Two-layer MLP pose head.

From the manuscript:

    "We attach a two-layer MLP pose head to the pretrained encoder, with a
    hidden dimension of 1024 and two output branches for translation and
    quaternion rotation."

The head takes the averaged deep patch tokens (or [CLS] token) of shape
``(B, D_l)`` and outputs:

- ``translation``: ``(B, 3)`` raw translation in meters,
- ``quaternion``: ``(B, 4)`` unit quaternion ``(w, x, y, z)``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PoseHead(nn.Module):
    """Two-layer MLP with separate translation and quaternion branches."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 1024,
        translation_dim: int = 3,
        quaternion_dim: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        if quaternion_dim != 4:
            raise ValueError("quaternion_dim must be 4 for unit quaternions.")
        self.shared = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )
        self.translation_branch = nn.Linear(hidden_dim, translation_dim)
        self.quaternion_branch = nn.Linear(hidden_dim, quaternion_dim)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.shared(features)
        t = self.translation_branch(h)
        q = self.quaternion_branch(h)
        # Always return unit quaternions to keep downstream losses scale-free.
        q = F.normalize(q, p=2, dim=-1, eps=1e-8)
        return {"translation": t, "quaternion": q}
