"""LocSSL losses.

Each function references the corresponding equation in the manuscript via its
docstring; see ``docs/ALGORITHM.md`` for a one-page mapping.
"""

from .global_path import (
    global_consistency_loss,
    global_path_loss,
    global_reconstruction_loss,
)
from .koleo import koleo_loss
from .local_path import (
    local_feature_loss,
    local_path_loss,
    local_relation_loss,
)
from .pose import pose_loss, quaternion_loss, translation_loss

__all__ = [
    "global_consistency_loss",
    "global_reconstruction_loss",
    "global_path_loss",
    "local_feature_loss",
    "local_relation_loss",
    "local_path_loss",
    "koleo_loss",
    "pose_loss",
    "translation_loss",
    "quaternion_loss",
]
