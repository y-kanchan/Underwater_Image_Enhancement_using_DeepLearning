"""
uienet.py — UIENet: U-Net with ResNet34 encoder, CBAM skip connections,
             dilated bottleneck, and multi-input fusion head.

Architecture overview:
    ┌────────────┐
    │  Fusion    │  raw + wb + clahe → fused (B,3,H,W)
    └─────┬──────┘
          ▼
    ┌────────────┐      ┌──────────┐
    │ Encoder    │─────►│  CBAM    │── skip connections
    │ (ResNet34) │      │  blocks  │
    └─────┬──────┘      └──────────┘
          ▼
    ┌────────────┐
    │ Dilated    │  rates = [2, 4]
    │ Bottleneck │
    └─────┬──────┘
          ▼
    ┌────────────┐
    │  Decoder   │  ← CBAM-attended skip features
    │ (4 stages) │
    └─────┬──────┘
          ▼
    ┌────────────┐
    │ Final conv │ → sigmoid → (B, 3, H, W)
    └────────────┘
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

from .cbam import CBAM
from .fusion import MultiInputFusion


# ---------------------------------------------------------------------------
# Dilated Bottleneck
# ---------------------------------------------------------------------------

class DilatedBottleneck(nn.Module):
    """Multi-scale dilated convolution bottleneck.

    Applies dilated convolutions at two rates (2, 4), concatenates the
    results, and fuses them via a 1×1 conv.

    Args:
        channels: Number of input (and output) channels.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.dil2 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.dil4 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d2 = self.dil2(x)
        d4 = self.dil4(x)
        return self.fuse(torch.cat([d2, d4], dim=1))


# ---------------------------------------------------------------------------
# Decoder block
# ---------------------------------------------------------------------------

class DecoderBlock(nn.Module):
    """Single U-Net decoder stage.

    Up-samples the feature map by 2×, concatenates the corresponding skip
    connection (after CBAM), and applies two 3×3 convolutions.

    Args:
        in_channels: Channels from the lower stage (after upsampling).
        skip_channels: Channels of the incoming skip connection.
        out_channels: Output channels of this block.
    """

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Handle spatial dimension mismatches from odd input sizes
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ---------------------------------------------------------------------------
# UIENet
# ---------------------------------------------------------------------------

class UIENet(nn.Module):
    """Underwater Image Enhancement Network.

    Combines:
        - Multi-input fusion (raw, wb, clahe)
        - ResNet34 pretrained encoder
        - CBAM attention on each skip connection
        - Dilated bottleneck (rates 2 & 4)
        - 4-stage decoder
        - Sigmoid output

    Args:
        pretrained: Whether to use ImageNet-pretrained ResNet34 weights.
    """

    # ResNet34 encoder channel widths at each stage
    ENCODER_CHANNELS: List[int] = [64, 64, 128, 256, 512]

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()

        # ------ Multi-input fusion head ------
        self.fusion = MultiInputFusion(in_channels_per_input=3, num_inputs=3)

        # ------ Encoder (ResNet34) ------
        resnet = models.resnet34(
            weights=models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None,
        )
        # Stage 0: conv1 + bn1 + relu  (stride 2)  → 64
        self.enc0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        # MaxPool (stride 2)
        self.pool = resnet.maxpool
        # Stage 1-4 (residual blocks)
        self.enc1 = resnet.layer1   # 64
        self.enc2 = resnet.layer2   # 128
        self.enc3 = resnet.layer3   # 256
        self.enc4 = resnet.layer4   # 512

        # ------ CBAM on skip connections ------
        self.cbam0 = CBAM(64)
        self.cbam1 = CBAM(64)
        self.cbam2 = CBAM(128)
        self.cbam3 = CBAM(256)

        # ------ Dilated bottleneck ------
        self.bottleneck = DilatedBottleneck(512)

        # ------ Decoder ------
        self.dec4 = DecoderBlock(512, 256, 256)
        self.dec3 = DecoderBlock(256, 128, 128)
        self.dec2 = DecoderBlock(128,  64,  64)
        self.dec1 = DecoderBlock( 64,  64,  64)

        # ------ Final head ------
        self.final_up = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)
        self.final_conv = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        raw: torch.Tensor,
        wb: torch.Tensor,
        clahe: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            raw:   (B, 3, H, W) — normalised raw input.
            wb:    (B, 3, H, W) — normalised white-balanced input.
            clahe: (B, 3, H, W) — normalised CLAHE input.

        Returns:
            Enhanced image tensor (B, 3, H, W) with values in [0, 1].
        """
        # ----- Fusion -----
        x = self.fusion(raw, wb, clahe)          # (B, 3, H, W)

        # ----- Encoder -----
        e0 = self.enc0(x)                        # (B,  64, H/2,  W/2)
        e0p = self.pool(e0)                      # (B,  64, H/4,  W/4)
        e1 = self.enc1(e0p)                      # (B,  64, H/4,  W/4)
        e2 = self.enc2(e1)                       # (B, 128, H/8,  W/8)
        e3 = self.enc3(e2)                       # (B, 256, H/16, W/16)
        e4 = self.enc4(e3)                       # (B, 512, H/32, W/32)

        # ----- Bottleneck -----
        b = self.bottleneck(e4)                  # (B, 512, H/32, W/32)

        # ----- Decoder with CBAM skip connections -----
        d4 = self.dec4(b,  self.cbam3(e3))       # (B, 256, H/16, W/16)
        d3 = self.dec3(d4, self.cbam2(e2))       # (B, 128, H/8,  W/8)
        d2 = self.dec2(d3, self.cbam1(e1))       # (B,  64, H/4,  W/4)
        d1 = self.dec1(d2, self.cbam0(e0))       # (B,  64, H/2,  W/2)

        # ----- Final up-sample to original resolution -----
        out = self.final_up(d1)                  # (B,  64, H, W)
        if out.shape[2:] != raw.shape[2:]:
            out = F.interpolate(out, size=raw.shape[2:], mode="bilinear", align_corners=False)
        out = self.final_conv(out)               # (B,   3, H, W)
        return out
