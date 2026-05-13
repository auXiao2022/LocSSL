"""Image transforms for LocSSL pretraining and pose-regression fine-tuning.

The pretraining pipeline produces *two views* (teacher + student) of the
same image with mild geometric augmentation. The fine-tuning pipeline
produces a single view with the pose-preserving augmentations used by
PoseNet/AtLoc-style models (color jitter, no random crops that change
intrinsics).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class TransformConfig:
    image_size: int = 256
    color_jitter: float = 0.4


def _normalize() -> T.Compose:
    return T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def pretrain_two_view_transform(cfg: TransformConfig | None = None):
    cfg = cfg or TransformConfig()
    base = T.Compose(
        [
            T.Resize(cfg.image_size, antialias=True),
            T.CenterCrop(cfg.image_size),
        ]
    )
    student_aug = T.Compose(
        [
            base,
            T.ColorJitter(cfg.color_jitter, cfg.color_jitter, cfg.color_jitter, 0.0),
            T.RandomGrayscale(p=0.2),
            _normalize(),
        ]
    )
    teacher_aug = T.Compose(
        [
            base,
            T.ColorJitter(
                cfg.color_jitter * 0.5, cfg.color_jitter * 0.5, cfg.color_jitter * 0.5, 0.0
            ),
            _normalize(),
        ]
    )

    def two_view(image) -> dict[str, torch.Tensor]:
        return {"student": student_aug(image), "teacher": teacher_aug(image)}

    return two_view


def finetune_train_transform(cfg: TransformConfig | None = None) -> T.Compose:
    cfg = cfg or TransformConfig()
    return T.Compose(
        [
            T.Resize(cfg.image_size, antialias=True),
            T.CenterCrop(cfg.image_size),
            T.ColorJitter(cfg.color_jitter, cfg.color_jitter, cfg.color_jitter, 0.0),
            _normalize(),
        ]
    )


def finetune_eval_transform(cfg: TransformConfig | None = None) -> T.Compose:
    cfg = cfg or TransformConfig()
    return T.Compose(
        [
            T.Resize(cfg.image_size, antialias=True),
            T.CenterCrop(cfg.image_size),
            _normalize(),
        ]
    )
