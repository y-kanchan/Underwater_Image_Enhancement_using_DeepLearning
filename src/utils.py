"""
utils.py — Utility functions for training, evaluation, and checkpointing.

Provides:
    - PSNR / SSIM metric computation
    - Checkpoint save / load helpers
    - Reproducibility seeding
    - AverageMeter for running metric tracking
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as _psnr
from skimage.metrics import structural_similarity as _ssim


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def seed_everything(seed: int = 42) -> None:
    """Set seeds for Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_psnr(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute PSNR between two images (HWC, float32, range [0, 1]).

    Args:
        pred: Predicted image, shape (H, W, C), dtype float32, range [0, 1].
        target: Ground-truth image, same spec as *pred*.

    Returns:
        PSNR value in dB.
    """
    return float(_psnr(target, pred, data_range=1.0))


def compute_ssim(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute SSIM between two images (HWC, float32, range [0, 1]).

    Args:
        pred: Predicted image, shape (H, W, C), dtype float32, range [0, 1].
        target: Ground-truth image, same spec as *pred*.

    Returns:
        SSIM scalar value.
    """
    return float(
        _ssim(target, pred, data_range=1.0, channel_axis=2, win_size=7)
    )


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Convert a (C, H, W) tensor in [0, 1] to an (H, W, C) float32 ndarray."""
    img = tensor.detach().cpu().clamp(0.0, 1.0).numpy()
    if img.ndim == 3:
        img = img.transpose(1, 2, 0)  # CHW → HWC
    return img.astype(np.float32)


def batch_psnr(preds: torch.Tensor, targets: torch.Tensor) -> float:
    """Return the mean PSNR over a batch of (B, C, H, W) tensors."""
    total = 0.0
    B = preds.size(0)
    for i in range(B):
        p_np = tensor_to_numpy(preds[i])
        t_np = tensor_to_numpy(targets[i])
        total += compute_psnr(p_np, t_np)
    return total / B


def batch_ssim(preds: torch.Tensor, targets: torch.Tensor) -> float:
    """Return the mean SSIM over a batch of (B, C, H, W) tensors."""
    total = 0.0
    B = preds.size(0)
    for i in range(B):
        p_np = tensor_to_numpy(preds[i])
        t_np = tensor_to_numpy(targets[i])
        total += compute_ssim(p_np, t_np)
    return total / B


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def save_checkpoint(
    state: Dict[str, Any],
    save_dir: str | Path,
    filename: str = "best_model.pth",
) -> Path:
    """Save a training checkpoint.

    Args:
        state: Dictionary with model_state_dict, optimizer_state_dict,
               scheduler_state_dict, epoch, best_psnr, etc.
        save_dir: Directory to save into (created if missing).
        filename: File name for the checkpoint.

    Returns:
        Full path to the saved checkpoint.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    path = save_dir / filename
    torch.save(state, path)
    return path


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    device: str | torch.device = "cpu",
) -> Dict[str, Any]:
    """Load a checkpoint into *model* (and optionally *optimizer* / *scheduler*).

    Returns:
        The full checkpoint dictionary so callers can read epoch / metrics.
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    return ckpt


# ---------------------------------------------------------------------------
# AverageMeter
# ---------------------------------------------------------------------------

class AverageMeter:
    """Tracks the running mean and count of a scalar value."""

    def __init__(self, name: str = "metric") -> None:
        self.name = name
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __repr__(self) -> str:
        return f"AverageMeter(name={self.name}, avg={self.avg:.4f}, count={self.count})"
