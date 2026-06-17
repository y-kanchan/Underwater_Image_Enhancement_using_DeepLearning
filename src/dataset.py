"""
dataset.py — UIEB Dataset loader with multi-input preprocessing.

Expected directory layout
─────────────────────────
  data/
  ├── raw/          # 890 paired raw underwater images  (+ 60 challenging)
  └── reference/    # 890 reference (ground-truth) images

The dataset:
    - Loads each raw image and its paired reference
    - Generates 3 preprocessing variants (raw, wb, clahe)
    - Applies torchvision transforms (resize 256 → crop 224, normalize)
    - Returns dict: raw, wb, clahe, target, filename

Splits:
    Train: 800 | Val: 45 | Test: 45  (from the 890 paired images)
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from .preprocess import (
    generate_multi_inputs,
    get_train_transforms,
    get_val_transforms,
    get_target_train_transforms,
    get_target_val_transforms,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _collect_image_paths(directory: str | Path) -> List[Path]:
    """Return sorted list of image file paths in *directory*."""
    d = Path(directory)
    paths = sorted(
        p for p in d.iterdir()
        if p.is_file() and p.suffix.lower() in _IMG_EXTENSIONS
    )
    return paths


def split_dataset(
    image_paths: List[Path],
    train_size: int = 800,
    val_size: int = 45,
    test_size: int = 45,
    seed: int = 42,
) -> Dict[str, List[Path]]:
    """Randomly split *image_paths* into train / val / test sets.

    Args:
        image_paths: All paired image paths (expected 890).
        train_size: Number of training images.
        val_size: Number of validation images.
        test_size: Number of test images.
        seed: Random seed for reproducibility.

    Returns:
        Dictionary with keys ``"train"``, ``"val"``, ``"test"``.
    """
    assert len(image_paths) >= train_size + val_size + test_size, (
        f"Not enough images: have {len(image_paths)}, "
        f"need {train_size + val_size + test_size}"
    )
    rng = random.Random(seed)
    shuffled = list(image_paths)
    rng.shuffle(shuffled)
    return {
        "train": shuffled[:train_size],
        "val":   shuffled[train_size : train_size + val_size],
        "test":  shuffled[train_size + val_size : train_size + val_size + test_size],
    }


# ---------------------------------------------------------------------------
# UIEB Dataset
# ---------------------------------------------------------------------------

class UIEBDataset(Dataset):
    """PyTorch Dataset for the UIEB benchmark.

    Each sample returns a dictionary with:
        - ``raw``   : (3, 224, 224) normalised raw input
        - ``wb``    : (3, 224, 224) normalised white-balanced input
        - ``clahe`` : (3, 224, 224) normalised CLAHE input
        - ``target``: (3, 224, 224) ground-truth in [0, 1]
        - ``filename``: stem of the image file

    Args:
        raw_paths: List of paths to raw underwater images.
        ref_dir: Directory containing reference images (same basenames).
        split: One of ``"train"`` or ``"val"`` / ``"test"``.
        resize: Resize dimension before cropping.
        crop: Final crop dimension.
    """

    def __init__(
        self,
        raw_paths: List[Path],
        ref_dir: str | Path,
        split: str = "train",
        resize: int = 256,
        crop: int = 224,
    ) -> None:
        super().__init__()
        self.raw_paths = raw_paths
        self.ref_dir = Path(ref_dir)
        self.split = split

        if split == "train":
            self.input_transform  = get_train_transforms(resize, crop)
            self.target_transform = get_target_train_transforms(resize, crop)
        else:
            self.input_transform  = get_val_transforms(resize, crop)
            self.target_transform = get_target_val_transforms(resize, crop)

        # Use a fixed seed per-sample to keep crops aligned across variants
        self._base_seed = 42

    def __len__(self) -> int:
        return len(self.raw_paths)

    def _find_reference(self, raw_path: Path) -> Path:
        """Locate the reference image matching *raw_path* by stem."""
        stem = raw_path.stem
        for ext in _IMG_EXTENSIONS:
            candidate = self.ref_dir / (stem + ext)
            if candidate.exists():
                return candidate
        raise FileNotFoundError(
            f"No reference image found for '{raw_path.name}' in {self.ref_dir}"
        )

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str]:
        raw_path = self.raw_paths[idx]
        ref_path = self._find_reference(raw_path)

        # Load images as BGR uint8
        raw_bgr = cv2.imread(str(raw_path), cv2.IMREAD_COLOR)
        ref_bgr = cv2.imread(str(ref_path), cv2.IMREAD_COLOR)

        if raw_bgr is None:
            raise RuntimeError(f"Failed to read image: {raw_path}")
        if ref_bgr is None:
            raise RuntimeError(f"Failed to read reference: {ref_path}")

        # Convert to RGB
        raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
        ref_rgb = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB)

        # Generate multi-inputs (still uint8 RGB after conversion)
        mi = generate_multi_inputs(raw_bgr)
        wb_rgb    = cv2.cvtColor(mi["wb"],    cv2.COLOR_BGR2RGB)
        clahe_rgb = cv2.cvtColor(mi["clahe"], cv2.COLOR_BGR2RGB)

        # Apply transforms with the SAME random state so crops are aligned
        seed = self._base_seed + idx
        raw_t   = self._apply_transform(raw_rgb,   self.input_transform,  seed)
        wb_t    = self._apply_transform(wb_rgb,     self.input_transform,  seed)
        clahe_t = self._apply_transform(clahe_rgb,  self.input_transform,  seed)
        target_t = self._apply_transform(ref_rgb,   self.target_transform, seed)

        return {
            "raw":      raw_t,
            "wb":       wb_t,
            "clahe":    clahe_t,
            "target":   target_t,
            "filename": raw_path.stem,
        }

    @staticmethod
    def _apply_transform(
        img: np.ndarray,
        transform,
        seed: int,
    ) -> torch.Tensor:
        """Apply *transform* with a fixed random seed to ensure spatial consistency."""
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        return transform(img)


# ---------------------------------------------------------------------------
# Convenience: build data-loaders
# ---------------------------------------------------------------------------

def build_dataloaders(
    raw_dir: str | Path,
    ref_dir: str | Path,
    batch_size: int = 8,
    num_workers: int = 4,
    seed: int = 42,
    resize: int = 256,
    crop: int = 224,
) -> Dict[str, DataLoader]:
    """Build train / val / test DataLoaders for UIEB.

    Args:
        raw_dir: Path to the directory of raw underwater images (890 paired).
        ref_dir: Path to the directory of reference images.
        batch_size: Mini-batch size.
        num_workers: DataLoader workers.
        seed: Random seed for split reproducibility.
        resize: Resize dimension.
        crop: Crop dimension.

    Returns:
        ``{"train": DataLoader, "val": DataLoader, "test": DataLoader}``
    """
    all_paths = _collect_image_paths(raw_dir)
    splits = split_dataset(all_paths, seed=seed)

    loaders: Dict[str, DataLoader] = {}
    for split_name in ("train", "val", "test"):
        ds = UIEBDataset(
            raw_paths=splits[split_name],
            ref_dir=ref_dir,
            split=split_name,
            resize=resize,
            crop=crop,
        )
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split_name == "train"),
            num_workers=num_workers,
            pin_memory=True,
            drop_last=(split_name == "train"),
        )
    return loaders
