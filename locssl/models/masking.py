"""Masking schemes for the global semantic and local geometric paths.

Two masks are needed during pretraining:

- ``M_g`` (*structured global mask*) covers a large fraction of patches
  (default 75%) using **block-wise** sampling so that the visible regions
  form contiguous islands. This forces the global semantic path to recover
  scene structure under substantial information removal.

- ``M_loc`` (*lightweight local mask*) covers a small fraction (default 25%)
  of patches scattered uniformly. The local path is meant to retain most
  fine-grained context.

Returned masks have shape ``(B, P)`` where ``P = grid_h * grid_w`` and
``True`` marks **masked** positions, matching the convention of
``torch.where(mask, mask_token, patch)``.

The block-wise scheme is inspired by SimMIM/iBOT: random rectangular blocks
are placed until the total masked-token count reaches the target ratio.
"""

from __future__ import annotations

from typing import Literal

import torch


def _grid_to_flat(idx_h: torch.Tensor, idx_w: torch.Tensor, grid_w: int) -> torch.Tensor:
    return idx_h * grid_w + idx_w


def build_global_mask(
    batch_size: int,
    grid_h: int,
    grid_w: int,
    mask_ratio: float = 0.75,
    min_block: int = 4,
    max_block: int = 24,
    aspect_min: float = 0.3,
    aspect_max: float = 3.3,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Block-wise structured global mask.

    Args:
        batch_size: Number of samples in the batch.
        grid_h, grid_w: Token grid resolution (e.g. 16x16 for 256/16).
        mask_ratio: Fraction of patches to mask. Manuscript default: 0.75.
        min_block, max_block: Bounds on the area of each random block (in
            tokens). The total area of all blocks is ``mask_ratio * P``.
        aspect_min, aspect_max: Bounds on block aspect ratio (h/w).
        generator: Optional :class:`torch.Generator` for reproducibility.
        device: Output device.

    Returns:
        ``(B, P)`` boolean tensor; True = masked, False = visible.
    """
    p = grid_h * grid_w
    target = int(round(mask_ratio * p))
    target = max(0, min(p, target))
    mask = torch.zeros(batch_size, p, dtype=torch.bool, device=device)
    if target == 0:
        return mask
    if target >= p:
        mask.fill_(True)
        return mask

    for b in range(batch_size):
        masked = mask[b]
        n_masked = 0
        # Safety cap to avoid pathological infinite loops.
        for _ in range(10_000):
            if n_masked >= target:
                break
            # Sample block area then aspect.
            area = float(
                torch.empty(1, device=device).uniform_(
                    float(min_block), float(max_block + 1), generator=generator
                ).item()
            )
            aspect = float(
                torch.empty(1, device=device).uniform_(
                    float(aspect_min), float(aspect_max), generator=generator
                ).item()
            )
            bh = max(1, int(round((area * aspect) ** 0.5)))
            bw = max(1, int(round((area / aspect) ** 0.5)))
            bh = min(bh, grid_h)
            bw = min(bw, grid_w)
            top = int(
                torch.randint(0, grid_h - bh + 1, (1,), device=device, generator=generator).item()
            )
            left = int(
                torch.randint(0, grid_w - bw + 1, (1,), device=device, generator=generator).item()
            )
            ys = torch.arange(top, top + bh, device=device)
            xs = torch.arange(left, left + bw, device=device)
            ii, jj = torch.meshgrid(ys, xs, indexing="ij")
            flat = _grid_to_flat(ii.reshape(-1), jj.reshape(-1), grid_w)
            before = int(masked.sum().item())
            masked[flat] = True
            after = int(masked.sum().item())
            n_masked += after - before
        # If we slightly overshot, randomly unmask back to target.
        excess = int(masked.sum().item()) - target
        if excess > 0:
            idx = torch.nonzero(masked, as_tuple=False).flatten()
            perm = torch.randperm(idx.numel(), device=device, generator=generator)[:excess]
            masked[idx[perm]] = False
        mask[b] = masked
    return mask


def build_local_mask(
    batch_size: int,
    grid_h: int,
    grid_w: int,
    mask_ratio: float = 0.25,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Lightweight, scattered local mask.

    Each sample independently selects ``mask_ratio * P`` random patch
    positions to mask. This is the random-MAE-style scheme.
    """
    p = grid_h * grid_w
    target = int(round(mask_ratio * p))
    target = max(0, min(p, target))
    mask = torch.zeros(batch_size, p, dtype=torch.bool, device=device)
    if target == 0:
        return mask
    for b in range(batch_size):
        perm = torch.randperm(p, device=device, generator=generator)[:target]
        mask[b, perm] = True
    return mask


def coverage_ratio(mask: torch.Tensor) -> float:
    """Fraction of True (masked) entries; useful for sanity tests."""
    return float(mask.float().mean().item())


__all__ = [
    "build_global_mask",
    "build_local_mask",
    "coverage_ratio",
]


# Re-export for callers that want a single entry point keyed by name.
def build_mask(
    kind: Literal["global", "local"],
    batch_size: int,
    grid_h: int,
    grid_w: int,
    mask_ratio: float,
    **kwargs,
) -> torch.Tensor:
    if kind == "global":
        return build_global_mask(batch_size, grid_h, grid_w, mask_ratio=mask_ratio, **kwargs)
    if kind == "local":
        return build_local_mask(batch_size, grid_h, grid_w, mask_ratio=mask_ratio, **kwargs)
    raise ValueError(f"Unknown mask kind: {kind}")
