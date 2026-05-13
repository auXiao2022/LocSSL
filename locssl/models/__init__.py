"""LocSSL model components.

Public API:

- :class:`ViTStudent`             ViT-S/16 student exposing deep + shallow tokens.
- :class:`EMATeacher`             EMA wrapper around the student.
- :func:`cosine_momentum_schedule` τ(t) used by the EMA update.
- :func:`build_global_mask`, :func:`build_local_mask`  Mask sampling.
- :class:`DeepProjection`, :class:`ShallowProjection`  π_l, π_s.
- :class:`MaskReconstruction`     Decoder for masked-token reconstruction.
- :class:`KoLeoHead`              Projection q(·) before KoLeo.
- :class:`PoseHead`               2-layer MLP pose head.
"""

from .masking import build_global_mask, build_local_mask, coverage_ratio
from .pose_head import PoseHead
from .projection import DeepProjection, KoLeoHead, MaskReconstruction, ShallowProjection
from .teacher import EMATeacher, cosine_momentum_schedule
from .vit import ViTConfig, ViTStudent

__all__ = [
    "ViTConfig",
    "ViTStudent",
    "EMATeacher",
    "cosine_momentum_schedule",
    "build_global_mask",
    "build_local_mask",
    "coverage_ratio",
    "DeepProjection",
    "ShallowProjection",
    "MaskReconstruction",
    "KoLeoHead",
    "PoseHead",
]
