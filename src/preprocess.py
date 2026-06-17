"""
preprocess.py — Preprocessing pipeline for the UIEB dataset.

Implements:
    1. Gray-world white balance
    2. CLAHE on the LAB colour space
    3. Multi-input generation (raw, white-balanced, CLAHE)
    4. Resize to 256 → random/center crop to 224
    5. ImageNet normalisation
"""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np
import torch
from torchvision import transforms

# ImageNet channel statistics
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ---------------------------------------------------------------------------
# White balance — Gray-world assumption
# ---------------------------------------------------------------------------

def white_balance_gray_world(img: np.ndarray) -> np.ndarray:
    """Apply gray-world white balance.

    Args:
        img: BGR uint8 image (H, W, 3).

    Returns:
        White-balanced BGR uint8 image.
    """
    img_float = img.astype(np.float32)
    avg_b = np.mean(img_float[:, :, 0])
    avg_g = np.mean(img_float[:, :, 1])
    avg_r = np.mean(img_float[:, :, 2])
    avg_gray = (avg_b + avg_g + avg_r) / 3.0

    # Scale each channel so its mean equals the overall gray value
    scale_b = avg_gray / (avg_b + 1e-6)
    scale_g = avg_gray / (avg_g + 1e-6)
    scale_r = avg_gray / (avg_r + 1e-6)

    balanced = img_float.copy()
    balanced[:, :, 0] = np.clip(balanced[:, :, 0] * scale_b, 0, 255)
    balanced[:, :, 1] = np.clip(balanced[:, :, 1] * scale_g, 0, 255)
    balanced[:, :, 2] = np.clip(balanced[:, :, 2] * scale_r, 0, 255)
    return balanced.astype(np.uint8)


# ---------------------------------------------------------------------------
# CLAHE on LAB colour space
# ---------------------------------------------------------------------------

def apply_clahe(
    img: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE on the L-channel of the LAB colour space.

    Args:
        img: BGR uint8 image (H, W, 3).
        clip_limit: Contrast limit for CLAHE.
        tile_grid_size: Grid size for CLAHE tiles.

    Returns:
        CLAHE-enhanced BGR uint8 image.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)

    lab_enhanced = cv2.merge([l_enhanced, a_channel, b_channel])
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)


# ---------------------------------------------------------------------------
# Multi-input generation
# ---------------------------------------------------------------------------

def generate_multi_inputs(
    img_bgr: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Generate the three preprocessing variants required by UIENet.

    Args:
        img_bgr: Raw BGR uint8 image (H, W, 3).

    Returns:
        Dictionary with keys ``"raw"``, ``"wb"``, ``"clahe"`` mapping to
        BGR uint8 images of the same spatial size as *img_bgr*.
    """
    wb_img    = white_balance_gray_world(img_bgr)
    clahe_img = apply_clahe(img_bgr)
    return {"raw": img_bgr, "wb": wb_img, "clahe": clahe_img}


# ---------------------------------------------------------------------------
# Torchvision transforms — resize / crop / normalize
# ---------------------------------------------------------------------------

def get_train_transforms(
    resize: int = 256,
    crop: int = 224,
) -> transforms.Compose:
    """Training transforms: resize → random crop → horizontal flip → normalize."""
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(resize),
        transforms.RandomCrop(crop),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_val_transforms(
    resize: int = 256,
    crop: int = 224,
) -> transforms.Compose:
    """Validation / test transforms: resize → center crop → normalize."""
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(resize),
        transforms.CenterCrop(crop),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_target_train_transforms(
    resize: int = 256,
    crop: int = 224,
) -> transforms.Compose:
    """Target transforms for training — no normalisation (ground truth stays in [0,1])."""
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(resize),
        transforms.RandomCrop(crop),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
    ])


def get_target_val_transforms(
    resize: int = 256,
    crop: int = 224,
) -> transforms.Compose:
    """Target transforms for validation — no normalisation."""
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(resize),
        transforms.CenterCrop(crop),
        transforms.ToTensor(),
    ])


# ---------------------------------------------------------------------------
# Inverse normalisation (for visualisation / metric computation)
# ---------------------------------------------------------------------------

def denormalize(tensor: torch.Tensor) -> torch.Tensor:
    """Invert ImageNet normalisation on a (C, H, W) or (B, C, H, W) tensor.

    The returned tensor is clamped to [0, 1].
    """
    mean = torch.tensor(IMAGENET_MEAN, device=tensor.device).view(-1, 1, 1)
    std  = torch.tensor(IMAGENET_STD,  device=tensor.device).view(-1, 1, 1)
    if tensor.ndim == 4:
        mean = mean.unsqueeze(0)
        std  = std.unsqueeze(0)
    return (tensor * std + mean).clamp(0.0, 1.0)
