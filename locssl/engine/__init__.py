"""Pretraining, fine-tuning and evaluation entry points.

These are the modules invoked by the console scripts declared in
``pyproject.toml`` (``locssl-pretrain``, ``locssl-finetune``,
``locssl-evaluate``).
"""

from . import evaluate, finetune, pretrain  # noqa: F401

__all__ = ["pretrain", "finetune", "evaluate"]
