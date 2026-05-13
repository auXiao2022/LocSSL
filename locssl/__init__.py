"""LocSSL: Dual-Path Self-Supervised Pretraining for Label-Efficient Camera Relocalization.

This package implements the framework described in the manuscript

    Xiao, Yin, Wen and Wei. "LocSSL: Dual-Path Self-Supervised Pretraining for
    Label-Efficient Camera Relocalization." The Visual Computer, 2026.

Top-level submodules:

- :mod:`locssl.models`   ViT-S/16 student, EMA teacher, masking, projections, pose head.
- :mod:`locssl.losses`   Global / local / KoLeo losses (matches Eqs. in Sec. "Loss Functions").
- :mod:`locssl.data`     RIO10, Oxford RobotCar, 7-Scenes datasets and transforms.
- :mod:`locssl.engine`   Pretraining, fine-tuning and evaluation entry points.
- :mod:`locssl.utils`    Logging, checkpoints, distributed helpers, seeds.

See ``docs/ALGORITHM.md`` for an equation-to-code mapping.
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
