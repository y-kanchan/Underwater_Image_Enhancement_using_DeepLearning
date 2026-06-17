"""
train.py — Full training pipeline for UIENet.

Features:
    - Mixed-precision training (torch.cuda.amp)
    - Adam optimizer with CosineAnnealingLR
    - Gradient clipping (max_norm = 1.0)
    - Weights & Biases logging
    - Best-model checkpointing by validation PSNR
    - Progress bars via tqdm

Usage:
    python -m src.train \
        --raw_dir data/raw \
        --ref_dir data/reference \
        --epochs 150 \
        --batch_size 8 \
        --lr 1e-4 \
        --save_dir experiments/run1
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

# Weights & Biases — optional
try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

from .dataset import build_dataloaders
from .model.uienet import UIENet
from .model.losses import CompositeLoss
from .utils import (
    AverageMeter,
    batch_psnr,
    batch_ssim,
    save_checkpoint,
    seed_everything,
)


# ---------------------------------------------------------------------------
# CLI arguments
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train UIENet on the UIEB dataset")
    # Data
    p.add_argument("--raw_dir",    type=str, default="data/raw",       help="Raw images directory")
    p.add_argument("--ref_dir",    type=str, default="data/reference", help="Reference images directory")
    # Training hyper-parameters
    p.add_argument("--epochs",     type=int,   default=150,   help="Total training epochs")
    p.add_argument("--batch_size", type=int,   default=8,     help="Mini-batch size")
    p.add_argument("--lr",         type=float, default=1e-4,  help="Initial learning rate")
    p.add_argument("--grad_clip",  type=float, default=1.0,   help="Max gradient norm")
    # Loss weights
    p.add_argument("--w_l1",       type=float, default=1.0,   help="L1 loss weight")
    p.add_argument("--w_perc",     type=float, default=0.1,   help="Perceptual loss weight")
    p.add_argument("--w_ssim",     type=float, default=0.5,   help="SSIM loss weight")
    # System
    p.add_argument("--num_workers", type=int,  default=4,     help="DataLoader workers")
    p.add_argument("--seed",        type=int,  default=42,    help="Random seed")
    p.add_argument("--save_dir",    type=str,  default="experiments/run1", help="Checkpoint directory")
    p.add_argument("--resume",      type=str,  default=None,  help="Path to checkpoint to resume from")
    p.add_argument("--wandb_project", type=str, default="UIENet", help="W&B project name")
    p.add_argument("--no_wandb",    action="store_true",       help="Disable W&B logging")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Training loop (one epoch)
# ---------------------------------------------------------------------------

@torch.enable_grad()
def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: CompositeLoss,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    grad_clip: float,
    epoch: int,
) -> dict[str, float]:
    """Run one training epoch. Returns average loss components and PSNR."""
    model.train()
    meters = {k: AverageMeter(k) for k in ("total", "l1", "perceptual", "ssim", "psnr")}

    pbar = tqdm(loader, desc=f"[Train] Epoch {epoch}", leave=False)
    for batch in pbar:
        raw   = batch["raw"].to(device, non_blocking=True)
        wb    = batch["wb"].to(device, non_blocking=True)
        clahe = batch["clahe"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(device_type="cuda", enabled=(device.type == "cuda")):
            pred = model(raw, wb, clahe)
            losses = criterion(pred, target)

        scaler.scale(losses["total"]).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        B = raw.size(0)
        with torch.no_grad():
            psnr_val = batch_psnr(pred, target)
        for k in ("total", "l1", "perceptual", "ssim"):
            meters[k].update(losses[k].item(), B)
        meters["psnr"].update(psnr_val, B)

        pbar.set_postfix(loss=f"{meters['total'].avg:.4f}", psnr=f"{meters['psnr'].avg:.2f}")

    return {k: m.avg for k, m in meters.items()}


# ---------------------------------------------------------------------------
# Validation loop
# ---------------------------------------------------------------------------

@torch.no_grad()
def validate(
    model: nn.Module,
    loader,
    criterion: CompositeLoss,
    device: torch.device,
    epoch: int,
) -> dict[str, float]:
    """Run validation. Returns average loss components, PSNR, and SSIM."""
    model.eval()
    meters = {k: AverageMeter(k) for k in ("total", "l1", "perceptual", "ssim", "psnr", "ssim_metric")}

    pbar = tqdm(loader, desc=f" [Val]  Epoch {epoch}", leave=False)
    for batch in pbar:
        raw   = batch["raw"].to(device, non_blocking=True)
        wb    = batch["wb"].to(device, non_blocking=True)
        clahe = batch["clahe"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)

        with autocast(device_type="cuda", enabled=(device.type == "cuda")):
            pred = model(raw, wb, clahe)
            losses = criterion(pred, target)

        B = raw.size(0)
        psnr_val = batch_psnr(pred, target)
        ssim_val = batch_ssim(pred, target)
        for k in ("total", "l1", "perceptual", "ssim"):
            meters[k].update(losses[k].item(), B)
        meters["psnr"].update(psnr_val, B)
        meters["ssim_metric"].update(ssim_val, B)

        pbar.set_postfix(psnr=f"{meters['psnr'].avg:.2f}", ssim=f"{meters['ssim_metric'].avg:.4f}")

    return {k: m.avg for k, m in meters.items()}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"▶ Device: {device}")

    # ----- Data -----
    loaders = build_dataloaders(
        raw_dir=args.raw_dir,
        ref_dir=args.ref_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    print(f"▶ Train: {len(loaders['train'].dataset)} | Val: {len(loaders['val'].dataset)} | Test: {len(loaders['test'].dataset)}")

    # ----- Model -----
    model = UIENet(pretrained=True).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"▶ UIENet trainable params: {total_params:,}")

    # ----- Loss -----
    criterion = CompositeLoss(
        w_l1=args.w_l1,
        w_perceptual=args.w_perc,
        w_ssim=args.w_ssim,
    ).to(device)

    # ----- Optimiser & Scheduler -----
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-7)
    scaler = GradScaler(enabled=(device.type == "cuda"))

    # ----- Resume -----
    start_epoch = 1
    best_psnr = 0.0
    if args.resume:
        from .utils import load_checkpoint
        ckpt = load_checkpoint(args.resume, model, optimizer, scheduler, device)
        start_epoch = ckpt.get("epoch", 0) + 1
        best_psnr = ckpt.get("best_psnr", 0.0)
        print(f"▶ Resumed from epoch {start_epoch - 1}, best PSNR = {best_psnr:.2f}")

    # ----- W&B -----
    use_wandb = HAS_WANDB and not args.no_wandb
    if use_wandb:
        wandb.init(
            project=args.wandb_project,
            config=vars(args),
            name=Path(args.save_dir).name,
        )
        wandb.watch(model, log="gradients", log_freq=50)

    # ----- Training -----
    save_dir = Path(args.save_dir)

    for epoch in range(start_epoch, args.epochs + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{args.epochs}  |  LR = {optimizer.param_groups[0]['lr']:.2e}")
        print(f"{'='*60}")

        train_metrics = train_one_epoch(
            model, loaders["train"], criterion, optimizer, scaler, device, args.grad_clip, epoch,
        )
        val_metrics = validate(model, loaders["val"], criterion, device, epoch)
        scheduler.step()

        # Logging
        print(
            f"  Train ▸ loss={train_metrics['total']:.4f}  PSNR={train_metrics['psnr']:.2f}"
        )
        print(
            f"  Val   ▸ loss={val_metrics['total']:.4f}  "
            f"PSNR={val_metrics['psnr']:.2f}  SSIM={val_metrics['ssim_metric']:.4f}"
        )

        if use_wandb:
            log = {}
            for k, v in train_metrics.items():
                log[f"train/{k}"] = v
            for k, v in val_metrics.items():
                log[f"val/{k}"] = v
            log["lr"] = optimizer.param_groups[0]["lr"]
            wandb.log(log, step=epoch)

        # Checkpoint — save best by PSNR
        if val_metrics["psnr"] > best_psnr:
            best_psnr = val_metrics["psnr"]
            path = save_checkpoint(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_psnr": best_psnr,
                },
                save_dir=save_dir,
                filename="best_model.pth",
            )
            print(f"  ★ New best model saved → {path}  (PSNR = {best_psnr:.2f})")

        # Also save latest every epoch for easy resume
        save_checkpoint(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_psnr": best_psnr,
            },
            save_dir=save_dir,
            filename="latest.pth",
        )

    print(f"\n✅ Training complete. Best validation PSNR: {best_psnr:.2f} dB")
    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
