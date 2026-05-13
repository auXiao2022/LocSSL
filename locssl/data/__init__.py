"""Dataset modules for LocSSL.

All three benchmark datasets share a single canonical on-disk layout
(:class:`CanonicalPoseDataset`) so that :mod:`locssl.engine.finetune` and
:mod:`locssl.engine.evaluate` can be dataset-agnostic.

Pretraining uses :class:`PretrainCorpus`, a flat unlabeled image dataset.
"""

from .canonical import CanonicalPoseDataset, CanonicalSample
from .oxford_robotcar import get_robotcar_dataset
from .pretrain_corpus import PretrainCorpus
from .rio10 import RIO10_SCENE_NAMES, get_rio10_dataset
from .seven_scenes import SEVEN_SCENES_NAMES, get_seven_scenes_dataset
from .transforms import (
    TransformConfig,
    finetune_eval_transform,
    finetune_train_transform,
    pretrain_two_view_transform,
)

__all__ = [
    "CanonicalPoseDataset",
    "CanonicalSample",
    "PretrainCorpus",
    "get_rio10_dataset",
    "RIO10_SCENE_NAMES",
    "get_seven_scenes_dataset",
    "SEVEN_SCENES_NAMES",
    "get_robotcar_dataset",
    "TransformConfig",
    "pretrain_two_view_transform",
    "finetune_train_transform",
    "finetune_eval_transform",
]
