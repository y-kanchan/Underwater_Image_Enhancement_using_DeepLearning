# Underwater Image Enhancement using Deep Learning

This project implements a deep learning pipeline for enhancing underwater images using a UIENet-style architecture. The model takes a raw underwater image and combines multiple preprocessing views (raw, white-balanced, and CLAHE-enhanced) to produce a clearer output.

## Overview

The repository contains:

- A PyTorch dataset loader for paired underwater/ground-truth images
- Preprocessing utilities for white balance and CLAHE
- A UIENet model with ResNet34 encoder, CBAM attention, and dilated bottleneck
- Training and evaluation utilities including PSNR/SSIM metrics
- Checkpoint saving and resume support

## Features

- Multi-input fusion of:
  - raw image
  - gray-world white-balanced image
  - CLAHE-enhanced image
- ResNet34-based encoder-decoder architecture
- CBAM attention modules for skip connections
- Composite loss using:
  - L1 loss
  - perceptual loss
  - SSIM loss
- Optional Weights & Biases logging
- Mixed precision training support on CUDA

## Project Structure

```text
.
├── requirements.txt
└── src
    ├── dataset.py          # Data loading and train/val/test splits
    ├── preprocess.py       # White balance, CLAHE, transforms
    ├── train.py            # Training pipeline and CLI
    ├── utils.py            # Metrics, checkpointing, seeding
    └── model
        ├── cbam.py         # CBAM attention module
        ├── fusion.py       # Multi-input fusion block
        ├── losses.py       # Composite loss definitions
        └── uienet.py       # Main model architecture
```

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

Core dependencies include:

- PyTorch
- torchvision
- OpenCV
- NumPy
- scikit-image
- albumentations
- matplotlib
- tqdm
- wandb (optional)

## Dataset Format

The training code expects this folder layout:

```text
data/
├── raw/
└── reference/
```

- `data/raw/` contains raw underwater images
- `data/reference/` contains matching reference (ground-truth) images
- Image names should match by filename stem (for example, `001.png` in `raw/` and `001.png` in `reference/`)

## Training

Run training from the repository root:

```bash
python -m src.train \
  --raw_dir data/raw \
  --ref_dir data/reference \
  --epochs 150 \
  --batch_size 8 \
  --lr 1e-4 \
  --save_dir experiments/run1
```

Useful arguments:

- `--raw_dir`: path to raw images
- `--ref_dir`: path to reference images
- `--epochs`: number of training epochs
- `--batch_size`: batch size
- `--lr`: learning rate
- `--grad_clip`: gradient clipping value
- `--save_dir`: directory for checkpoints
- `--resume`: path to checkpoint for resuming training
- `--no_wandb`: disable Weights & Biases logging

## Output

The training script saves:

- `best_model.pth` — best checkpoint based on validation PSNR
- `latest.pth` — most recent checkpoint

These are stored in the directory specified by `--save_dir`.

## Notes

- The code assumes a CUDA-capable GPU for efficient training, but it can run on CPU if needed.
- The dataset loader uses a fixed split convention of 800 training images, 45 validation images, and 45 test images by default.
- The preprocessing pipeline uses ImageNet normalization for the inputs.

