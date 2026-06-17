"""
losses.py — Composite loss for underwater image enhancement.

Components:
    1. L1 Loss (pixel-level reconstruction)
    2. VGG16 Perceptual Loss (feature-level similarity)
    3. SSIM Loss (structural similarity)

Default weights:  L1 = 1.0,  Perceptual = 0.1,  SSIM = 0.5
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from pytorch_msssim import ssim as _ssim_fn


# ---------------------------------------------------------------------------
# VGG16 feature extractor (frozen)
# ---------------------------------------------------------------------------

class VGG16Features(nn.Module):
    """Extract intermediate feature maps from a pretrained VGG16.

    By default we extract features right after ReLU at layers:
        relu1_2 (index 3), relu2_2 (8), relu3_3 (15), relu4_3 (22)

    All parameters are frozen — this module is never trained.
    """

    DEFAULT_LAYERS: List[int] = [3, 8, 15, 22]

    def __init__(self, layer_indices: List[int] | None = None) -> None:
        super().__init__()
        self.layer_indices = layer_indices or self.DEFAULT_LAYERS

        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        max_idx = max(self.layer_indices) + 1
        self.features = nn.Sequential(*list(vgg.features.children())[:max_idx])

        # Freeze everything
        for param in self.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Return feature maps at the configured layer indices."""
        feats: List[torch.Tensor] = []
        for idx, layer in enumerate(self.features):
            x = layer(x)
            if idx in self.layer_indices:
                feats.append(x)
        return feats


# ---------------------------------------------------------------------------
# Perceptual loss
# ---------------------------------------------------------------------------

class PerceptualLoss(nn.Module):
    """VGG16-based perceptual (content) loss.

    Computes the mean L1 distance between VGG feature maps of the predicted
    and target images.
    """

    def __init__(self) -> None:
        super().__init__()
        self.vgg = VGG16Features()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, 3, H, W) predicted image in [0, 1].
            target: (B, 3, H, W) ground-truth image in [0, 1].

        Returns:
            Scalar perceptual loss.
        """
        pred_feats   = self.vgg(pred)
        target_feats = self.vgg(target)
        loss = torch.tensor(0.0, device=pred.device)
        for pf, tf in zip(pred_feats, target_feats):
            loss = loss + F.l1_loss(pf, tf)
        return loss / len(pred_feats)


# ---------------------------------------------------------------------------
# SSIM loss
# ---------------------------------------------------------------------------

class SSIMLoss(nn.Module):
    """Structural Similarity Index loss: 1 − SSIM(pred, target).

    Uses a multi-scale-friendly window of size 7.
    """

    def __init__(self, win_size: int = 7) -> None:
        super().__init__()
        self.win_size = win_size

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, 3, H, W) in [0, 1].
            target: (B, 3, H, W) in [0, 1].

        Returns:
            Scalar SSIM loss (1 − SSIM).
        """
        ssim_val = _ssim_fn(
            pred, target,
            data_range=1.0,
            size_average=True,
            win_size=self.win_size,
        )
        return 1.0 - ssim_val


# ---------------------------------------------------------------------------
# Composite loss
# ---------------------------------------------------------------------------

class CompositeLoss(nn.Module):
    """Weighted combination of L1 + Perceptual + SSIM losses.

    Args:
        w_l1: Weight for L1 loss.
        w_perceptual: Weight for VGG perceptual loss.
        w_ssim: Weight for SSIM loss.
    """

    def __init__(
        self,
        w_l1: float = 1.0,
        w_perceptual: float = 0.1,
        w_ssim: float = 0.5,
    ) -> None:
        super().__init__()
        self.w_l1 = w_l1
        self.w_perceptual = w_perceptual
        self.w_ssim = w_ssim

        self.l1_loss = nn.L1Loss()
        self.perceptual_loss = PerceptualLoss()
        self.ssim_loss = SSIMLoss()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute the composite loss and return individual components.

        Args:
            pred: (B, 3, H, W) model prediction in [0, 1].
            target: (B, 3, H, W) ground-truth in [0, 1].

        Returns:
            Dictionary with keys:
                ``"total"``, ``"l1"``, ``"perceptual"``, ``"ssim"``
        """
        l1   = self.l1_loss(pred, target)
        perc = self.perceptual_loss(pred, target)
        ssim = self.ssim_loss(pred, target)

        total = self.w_l1 * l1 + self.w_perceptual * perc + self.w_ssim * ssim

        return {
            "total": total,
            "l1": l1,
            "perceptual": perc,
            "ssim": ssim,
        }
