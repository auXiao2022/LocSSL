"""Unit tests for :mod:`locssl.models.masking`."""

from __future__ import annotations

import torch

from locssl.models.masking import build_global_mask, build_local_mask, coverage_ratio


def test_global_mask_shape_and_dtype():
    mask = build_global_mask(batch_size=4, grid_h=16, grid_w=16, mask_ratio=0.75)
    assert mask.shape == (4, 256)
    assert mask.dtype == torch.bool


def test_global_mask_ratio_within_tolerance():
    mask = build_global_mask(batch_size=8, grid_h=16, grid_w=16, mask_ratio=0.75)
    # Per-sample ratio should land exactly at 75% (post-trim).
    per_sample = mask.float().mean(dim=1)
    assert torch.allclose(per_sample, torch.full_like(per_sample, 0.75), atol=0.02)


def test_local_mask_ratio_exact_per_sample():
    mask = build_local_mask(batch_size=4, grid_h=16, grid_w=16, mask_ratio=0.25)
    counts = mask.sum(dim=1)
    expected = round(0.25 * 256)
    assert (counts == expected).all(), counts


def test_global_mask_block_structure():
    """The global mask should produce *contiguous* masked regions, not the
    fully scattered MAE-style mask. We measure this by counting connected
    rows with masked tokens; for a block-wise mask, masked tokens should be
    spatially clumped."""
    mask = build_global_mask(batch_size=1, grid_h=16, grid_w=16, mask_ratio=0.75)
    grid = mask.view(16, 16)
    # Count of vertical runs of length >= 2 in the masked grid.
    runs = ((grid[:-1] & grid[1:]).sum().item())
    # For purely scattered noise, the expected number of vertical "True->True"
    # transitions is roughly 0.75^2 * 240 ≈ 135. A block-wise mask should
    # produce noticeably more vertical adjacencies than that.
    assert runs > 150, f"global mask seems too scattered: vertical runs={runs}"


def test_full_and_empty_ratios():
    full = build_global_mask(batch_size=2, grid_h=8, grid_w=8, mask_ratio=1.0)
    empty = build_global_mask(batch_size=2, grid_h=8, grid_w=8, mask_ratio=0.0)
    assert coverage_ratio(full) == 1.0
    assert coverage_ratio(empty) == 0.0
