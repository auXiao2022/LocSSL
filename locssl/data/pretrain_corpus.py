"""Unlabeled pretraining corpus.

The SSL pretraining stage uses the union of *training-split* images across
RIO10, Oxford RobotCar and 7-Scenes (no pose labels are consumed). This
module exposes :class:`PretrainCorpus`, a flat image dataset that yields
two augmented views per image for the teacher / student.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from PIL import Image
from torch.utils.data import Dataset


_IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


def _list_images(roots: Iterable[Path]) -> list[Path]:
    out: list[Path] = []
    for r in roots:
        if not r.exists():
            continue
        for p in r.rglob("*"):
            if p.suffix.lower() in _IMG_EXT:
                out.append(p)
    return sorted(out)


class PretrainCorpus(Dataset):
    """Flat image dataset for SSL pretraining.

    Args:
        rgb_roots: One or more directories under which to recursively collect
            RGB images. Typically these are the ``rgb/`` directories of every
            *training* scene/sequence across the configured datasets.
        transform: Callable that takes a PIL image and returns a dict
            ``{"student": tensor, "teacher": tensor}``. Use
            :func:`locssl.data.transforms.pretrain_two_view_transform`.
    """

    def __init__(self, rgb_roots: Iterable[str | Path], transform):
        self.image_paths = _list_images(Path(p) for p in rgb_roots)
        if not self.image_paths:
            raise FileNotFoundError(
                f"no images found under any of: {[str(p) for p in rgb_roots]}"
            )
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict:
        path = self.image_paths[idx]
        with Image.open(path) as im:
            img = im.convert("RGB")
        views = self.transform(img)
        return {**views, "path": str(path)}
