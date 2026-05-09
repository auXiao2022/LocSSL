"""LocSSL encoder wrapper that mimics the SuperPoint output contract.

This is the encoder side of the LocSSL framework. By default it uses a
DINOv2 ViT-S/14 backbone as a placeholder for the LocSSL self-supervised
pretrained weights; the wrapper itself is agnostic and can be initialized
with any ViT-style backbone exposing `forward_features` returning patch
tokens.

- Backbone (default): DINOv2 ViT-S/14 via torch.hub (`facebookresearch/dinov2`).
- Output: dense feature map of shape (B, 256, H/8, W/8), L2-normalized along
  the channel dim, so it can be a drop-in replacement for SuperPoint
  descriptors used by the downstream relocalization pipeline
  (KpDetector + Gaussian feature field).

Implementation choices:
1. Resize/pad input so H and W are multiples of 14 (ViT patch size).
2. Take the final patch tokens, reshape to (B, embed_dim, H/14, W/14).
3. 1x1 conv projection embed_dim -> 256, frozen (random init by default).
4. Bilinear upsample from (H/14, W/14) to the original (H/8, W/8).
5. L2 normalize along channels.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as tvf


# Match the patch size of the underlying ViT-*/14 backbone.
VIT_PATCH = 14
# Match SuperPoint's effective stride so the output spatial size is identical.
SP_STRIDE = 8


class LocSSLEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = "dinov2_vits14",
        out_channels: int = 256,
        target_stride: int = SP_STRIDE,
    ):
        super().__init__()
        self.model_name = model_name

        self.out_channels = out_channels
        self.target_stride = target_stride

        print(f"Loading LocSSL encoder backbone: {model_name} ...")
        # Default to DINOv2 weights as a placeholder for LocSSL pretraining.
        # Prefer the locally cached repo at
        # ~/.cache/torch/hub/facebookresearch_dinov2_main to avoid hitting
        # GitHub on every run; fall back to remote if the cache is missing.
        local_repo = os.path.expanduser(
            "~/.cache/torch/hub/facebookresearch_dinov2_main"
        )
        if os.path.isdir(local_repo):
            self.backbone = torch.hub.load(
                local_repo, model_name, source="local", trust_repo=True
            )
        else:
            self.backbone = torch.hub.load(
                "facebookresearch/dinov2", model_name, trust_repo=True
            )
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        embed_dim = int(getattr(self.backbone, "embed_dim", 384))
        self.embed_dim = embed_dim

        # 1x1 conv projection embed_dim -> out_channels, frozen random init.
        self.proj = nn.Conv2d(embed_dim, out_channels, kernel_size=1, bias=False)
        nn.init.kaiming_normal_(self.proj.weight, nonlinearity="linear")
        for p in self.proj.parameters():
            p.requires_grad = False

        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        self.norm_image = tvf.Normalize(mean=mean, std=std)

        print(
            f"Loaded LocSSL encoder (backbone={model_name}, embed_dim={embed_dim}) "
            f"-> projected to {out_channels}, target_stride={target_stride}"
        )

    @staticmethod
    def _pad_to_multiple(x: torch.Tensor, multiple: int) -> tuple[torch.Tensor, int, int]:
        """Right/bottom-pad so spatial dims are multiples of `multiple`.

        Returns the padded tensor and (pad_h, pad_w) used.
        """
        _, _, h, w = x.shape
        new_h = int(math.ceil(h / multiple) * multiple)
        new_w = int(math.ceil(w / multiple) * multiple)
        pad_h = new_h - h
        pad_w = new_w - w
        if pad_h == 0 and pad_w == 0:
            return x, 0, 0
        # F.pad expects (left, right, top, bottom)
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        return x, pad_h, pad_w

    @torch.no_grad()
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Args:
            image: (B, 3, H, W), values in [0, 1] (consistent with the rest
                of STDLoc's encoder pipeline).

        Returns:
            (B, out_channels, H/target_stride, W/target_stride), L2-normalized.
        """
        if image.dim() != 4 or image.size(1) != 3:
            raise ValueError(
                f"Expected image of shape (B, 3, H, W), got {tuple(image.shape)}"
            )

        b, _, h_in, w_in = image.shape

        # Output spatial size at SuperPoint-equivalent stride.
        out_h = h_in // self.target_stride
        out_w = w_in // self.target_stride
        if out_h <= 0 or out_w <= 0:
            raise ValueError(
                f"Input too small: ({h_in}, {w_in}) for stride {self.target_stride}"
            )

        # 1) ImageNet normalize (per-sample is fine since Normalize broadcasts).
        x = self.norm_image(image)

        # 2) Pad to multiple of the ViT patch size.
        x, _, _ = self._pad_to_multiple(x, VIT_PATCH)
        _, _, h_pad, w_pad = x.shape
        gh = h_pad // VIT_PATCH
        gw = w_pad // VIT_PATCH

        # 3) Forward through the ViT backbone; use forward_features to get patch tokens.
        feats = self.backbone.forward_features(x)
        # `forward_features` returns a dict containing `x_norm_patchtokens`
        # of shape (B, gh * gw, embed_dim).
        patch_tokens = feats["x_norm_patchtokens"]
        if patch_tokens.shape[1] != gh * gw:
            raise RuntimeError(
                f"Unexpected token count {patch_tokens.shape[1]} vs gh*gw={gh*gw}"
            )
        # (B, gh*gw, C) -> (B, C, gh, gw)
        tokens = patch_tokens.transpose(1, 2).reshape(b, self.embed_dim, gh, gw)

        # 4) 1x1 conv project embed_dim -> 256.
        tokens = self.proj(tokens)

        # 5) Upsample to SuperPoint-equivalent grid.
        tokens = F.interpolate(
            tokens, size=(out_h, out_w), mode="bilinear", align_corners=False
        )

        # 6) L2 normalize along channels (match SuperPoint descriptor norm).
        tokens = F.normalize(tokens, p=2, dim=1)
        return tokens
