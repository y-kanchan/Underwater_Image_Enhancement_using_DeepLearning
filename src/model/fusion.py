"""
fusion.py — Multi-Input Fusion module.

Combines three pre-processed versions of the input image (raw, white-balanced,
CLAHE) into a single 3-channel feature map via a learnable gating mechanism.

Architecture:
    1. Concatenate the 3 inputs along the channel axis → 9 channels
    2. 1×1 conv to produce 3 gating logits per spatial location
    3. Softmax over the 3 inputs to get soft attention gates
    4. Weighted sum of the three 3-channel inputs using the gates
    5. Final 1×1 conv to refine the fused features → 3 channels
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiInputFusion(nn.Module):
    """Learnable gating fusion for raw / white-balanced / CLAHE inputs.

    Args:
        in_channels_per_input: Channels per input image (default 3 for RGB).
        num_inputs: Number of input variants to fuse (default 3).
    """

    def __init__(
        self,
        in_channels_per_input: int = 3,
        num_inputs: int = 3,
    ) -> None:
        super().__init__()
        total_in = in_channels_per_input * num_inputs  # 9
        self.num_inputs = num_inputs
        self.c = in_channels_per_input

        # Gating network — produces one scalar weight per input per spatial position
        self.gate_conv = nn.Sequential(
            nn.Conv2d(total_in, total_in, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(total_in),
            nn.ReLU(inplace=True),
            nn.Conv2d(total_in, num_inputs, kernel_size=1, bias=False),
        )

        # Refinement after weighted fusion
        self.refine = nn.Sequential(
            nn.Conv2d(in_channels_per_input, in_channels_per_input, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels_per_input),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        raw: torch.Tensor,
        wb: torch.Tensor,
        clahe: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse three 3-channel inputs into a single 3-channel output.

        Args:
            raw:   (B, 3, H, W) — raw input.
            wb:    (B, 3, H, W) — white-balanced input.
            clahe: (B, 3, H, W) — CLAHE-enhanced input.

        Returns:
            Fused tensor of shape (B, 3, H, W).
        """
        # Concatenate along channel axis → (B, 9, H, W)
        concat = torch.cat([raw, wb, clahe], dim=1)

        # Gating logits → (B, 3, H, W)
        gate_logits = self.gate_conv(concat)
        # Soft attention weights over the 3 inputs → (B, 3, H, W)
        gates = F.softmax(gate_logits, dim=1)

        # Stack inputs → (B, 3, 3, H, W)  [num_inputs, channels, H, W]
        stacked = torch.stack([raw, wb, clahe], dim=1)  # (B, 3, 3, H, W)

        # Expand gates → (B, 3, 1, H, W) and weight
        gates = gates.unsqueeze(2)                      # (B, 3, 1, H, W)
        fused = (stacked * gates).sum(dim=1)            # (B, 3, H, W)

        # Refinement
        fused = self.refine(fused)
        return fused
