"""ViT-S/16 student backbone exposing both deep and shallow patch tokens.

The LocSSL pretraining uses a single ViT backbone whose intermediate
representations feed two paths:

- the **global semantic path** consumes deep features :math:`\\mathbf{F}_l`
  taken from the *last* transformer block (matching common ViT SSL practice);
- the **local geometric path** consumes shallow features
  :math:`\\mathbf{F}_s` taken from an early block (default: ``shallow_layer = 4``
  out of 12 blocks for ViT-S/16).

We use ``timm`` for the backbone definition and weights, then expose a
``forward_tokens`` API that returns the patch tokens at the requested layers
without the [CLS] token.

The wrapper supports a *masked* forward path used during pretraining: a set
of patch positions are replaced by a learnable ``[MASK]`` token before the
transformer blocks are run, following the standard masked-image-modeling
convention.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

try:
    import timm  # type: ignore
except ImportError as e:  # pragma: no cover - environment misconfiguration
    raise ImportError(
        "LocSSL requires the `timm` package. Install with `pip install timm>=1.0.11`."
    ) from e


@dataclass
class ViTConfig:
    model_name: str = "vit_small_patch16_224"
    img_size: int = 256
    pretrained: bool = True
    shallow_layer: int = 4  # 1-indexed; deep_layer = depth (last block).

    def __post_init__(self):
        if self.shallow_layer < 1:
            raise ValueError(f"shallow_layer must be >= 1, got {self.shallow_layer}")


class ViTStudent(nn.Module):
    """ViT student that exposes shallow + deep patch tokens.

    Args:
        config: A :class:`ViTConfig` instance.

    Inputs:
        ``image``: ``(B, 3, H, W)`` tensor with values in ``[0, 1]`` after
        ImageNet normalization done by the dataloader.
        ``mask``: optional bool tensor of shape ``(B, P)``; positions where
        the value is True are replaced by the learnable ``[MASK]`` token.

    Outputs (a dict):
        ``deep`` ``(B, P, D_l)`` patch tokens from the final block.
        ``shallow`` ``(B, P, D_s)`` patch tokens from ``config.shallow_layer``.
        ``cls`` ``(B, D_l)`` final CLS token (optional, used for KoLeo head input).
    """

    def __init__(self, config: ViTConfig | None = None):
        super().__init__()
        self.config = config or ViTConfig()
        self.backbone = timm.create_model(
            self.config.model_name,
            pretrained=self.config.pretrained,
            img_size=self.config.img_size,
            num_classes=0,  # remove classifier head; we consume tokens directly.
        )
        depth = len(self.backbone.blocks)
        if self.config.shallow_layer > depth:
            raise ValueError(
                f"shallow_layer ({self.config.shallow_layer}) > backbone depth ({depth})."
            )
        self.deep_layer = depth
        self.shallow_layer = self.config.shallow_layer
        self.embed_dim = int(self.backbone.embed_dim)

        # Learnable [MASK] token for masked-image-modeling.
        self.mask_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    @property
    def num_patches(self) -> int:
        # Many timm ViT versions expose patch_embed.num_patches.
        return int(self.backbone.patch_embed.num_patches)

    @property
    def deep_dim(self) -> int:
        return self.embed_dim

    @property
    def shallow_dim(self) -> int:
        return self.embed_dim  # ViT keeps a constant width across blocks.

    def _embed(self, image: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """Run patch + positional embedding and apply [MASK] tokens."""
        x = self.backbone.patch_embed(image)  # (B, P, D)
        if mask is not None:
            if mask.shape != x.shape[:2]:
                raise ValueError(f"mask shape {tuple(mask.shape)} != tokens {tuple(x.shape[:2])}")
            mask_tokens = self.mask_token.expand(x.shape[0], x.shape[1], -1)
            x = torch.where(mask.unsqueeze(-1), mask_tokens, x)
        # _pos_embed prepends [CLS] (and dist token if present) and adds positions.
        x = self.backbone._pos_embed(x)
        # Some timm versions also apply a patch dropout / norm_pre here.
        if hasattr(self.backbone, "patch_drop"):
            x = self.backbone.patch_drop(x)
        if hasattr(self.backbone, "norm_pre"):
            x = self.backbone.norm_pre(x)
        return x

    def forward_tokens(
        self,
        image: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward and return shallow + deep patch tokens (no [CLS])."""
        x = self._embed(image, mask)
        shallow_tokens: torch.Tensor | None = None
        for i, blk in enumerate(self.backbone.blocks, start=1):
            x = blk(x)
            if i == self.shallow_layer:
                shallow_tokens = x.clone()
        deep_tokens = self.backbone.norm(x)

        # Drop the prefix tokens (CLS, optional dist) to keep only patch tokens.
        n_prefix = deep_tokens.shape[1] - self.num_patches
        cls = deep_tokens[:, 0] if n_prefix >= 1 else deep_tokens.mean(dim=1)
        deep_patches = deep_tokens[:, n_prefix:]
        assert shallow_tokens is not None
        shallow_patches = shallow_tokens[:, n_prefix:]

        return {
            "deep": deep_patches,        # (B, P, D_l)
            "shallow": shallow_patches,  # (B, P, D_s)
            "cls": cls,                  # (B, D_l)
        }

    def forward(self, image: torch.Tensor, mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        return self.forward_tokens(image, mask)
