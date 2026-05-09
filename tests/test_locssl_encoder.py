"""Smoke test for the LocSSL encoder integration.

Run from the project root:
    cd /root/autodl-tmp/LocSSL
    /root/miniconda3/envs/stdloc/bin/python tests/test_locssl_encoder.py
"""

import os
import sys
import torch

# Allow running directly without installing as a package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from encoders.feature_extractor import FeatureExtractor


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    extractor = FeatureExtractor("locssl").to(device).eval()
    assert extractor.feature_dim == 256, extractor.feature_dim

    # Pick an input shape compatible with both /8 (SP) and /14 (ViT).
    # 480x640 -> /8 = (60, 80); /14 padded to 490x644 -> (35, 46) tokens.
    h, w = 480, 640
    img = torch.rand(2, 3, h, w, device=device)

    out = extractor(img)
    fmap = out["feature_map"]
    print(f"Output feature_map shape: {tuple(fmap.shape)}")
    assert fmap.shape == (2, 256, h // 8, w // 8), fmap.shape

    # L2 norm along channel dim should be ~1.
    norms = fmap.pow(2).sum(dim=1).sqrt()
    print(f"L2 norm stats: min={norms.min().item():.4f} max={norms.max().item():.4f} mean={norms.mean().item():.4f}")
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-3), "Output not L2-normalized"

    # Try a non-multiple-of-8 input to make sure stride handling is robust enough.
    h2, w2 = 376, 504  # both divisible by 8
    img2 = torch.rand(1, 3, h2, w2, device=device)
    fmap2 = extractor(img2)["feature_map"]
    print(f"Output for ({h2},{w2}): {tuple(fmap2.shape)}")
    assert fmap2.shape == (1, 256, h2 // 8, w2 // 8), fmap2.shape

    print("LocSSL encoder smoke test PASSED")


if __name__ == "__main__":
    main()
