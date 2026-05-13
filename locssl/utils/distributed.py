"""Distributed-training helpers (single-GPU friendly).

The codebase is intentionally usable on a single GPU. These helpers degrade
gracefully when ``torch.distributed`` is not initialized.
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist


def is_dist_avail_and_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_world_size() -> int:
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()


def get_rank() -> int:
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()


def is_main_process() -> bool:
    return get_rank() == 0


def init_distributed_mode() -> bool:
    """Initialize torch.distributed from environment variables if present.

    Returns:
        True if a distributed group was initialized, False otherwise.
    """
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return False
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    dist.init_process_group(
        backend="nccl" if torch.cuda.is_available() else "gloo",
        rank=rank,
        world_size=world_size,
    )
    return True


def all_reduce_mean(tensor: torch.Tensor) -> torch.Tensor:
    """All-reduce a scalar tensor and return the mean across ranks."""
    if not is_dist_avail_and_initialized():
        return tensor
    out = tensor.clone().detach()
    dist.all_reduce(out, op=dist.ReduceOp.SUM)
    out /= get_world_size()
    return out
