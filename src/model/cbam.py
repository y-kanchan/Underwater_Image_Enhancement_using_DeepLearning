"""
cbam.py — Convolutional Block Attention Module (CBAM).

Reference: Woo et al., "CBAM: Convolutional Block Attention Module", ECCV 2018.

Implements:
    - ChannelAttention  — squeeze-and-excitation style channel recalibration
    - SpatialAttention  — 7×7 conv spatial recalibration
    - CBAM              — sequential channel → spatial attention
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """Channel attention sub-module.

    Uses both global average pooling and global max pooling, feeds through a
    shared two-layer MLP, and combines with a sigmoid gate.

    Args:
        in_channels: Number of input feature channels.
        reduction: Channel reduction ratio for the bottleneck MLP.
    """

    def __init__(self, in_channels: int, reduction: int = 16) -> None:
        super().__init__()
        mid = max(in_channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, in_channels, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)

        Returns:
            Channel attention map scaled input, same shape as *x*.
        """
        B, C, _, _ = x.shape

        # Global average pool → (B, C)
        avg_pool = F.adaptive_avg_pool2d(x, 1).view(B, C)
        # Global max pool   → (B, C)
        max_pool = F.adaptive_max_pool2d(x, 1).view(B, C)

        avg_out = self.mlp(avg_pool)
        max_out = self.mlp(max_pool)

        # Combine and gate
        attn = torch.sigmoid(avg_out + max_out).view(B, C, 1, 1)
        return x * attn


class SpatialAttention(nn.Module):
    """Spatial attention sub-module.

    Concatenates channel-wise average and max features, then applies a 7×7
    convolution followed by a sigmoid gate.

    Args:
        kernel_size: Spatial convolution kernel size (default 7).
    """

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)

        Returns:
            Spatially-attended feature map, same shape as *x*.
        """
        avg_out = torch.mean(x, dim=1, keepdim=True)         # (B, 1, H, W)
        max_out = torch.max(x, dim=1, keepdim=True).values    # (B, 1, H, W)
        combined = torch.cat([avg_out, max_out], dim=1)        # (B, 2, H, W)
        attn = torch.sigmoid(self.conv(combined))              # (B, 1, H, W)
        return x * attn


class CBAM(nn.Module):
    """Convolutional Block Attention Module.

    Sequentially applies channel attention → spatial attention.

    Args:
        in_channels: Number of input feature channels.
        reduction: Reduction ratio for the channel attention MLP.
        spatial_kernel_size: Kernel size for the spatial attention conv.
    """

    def __init__(
        self,
        in_channels: int,
        reduction: int = 16,
        spatial_kernel_size: int = 7,
    ) -> None:
        super().__init__()
        self.channel_attn = ChannelAttention(in_channels, reduction)
        self.spatial_attn = SpatialAttention(spatial_kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply CBAM: channel attention followed by spatial attention."""
        x = self.channel_attn(x)
        x = self.spatial_attn(x)
        return x
