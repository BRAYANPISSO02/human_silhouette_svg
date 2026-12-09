"""Fine-tuning Informative Drawings with a conditional 70x70 PatchGAN discriminator."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from silhouette_svg.config import resolve_device, settings
from silhouette_svg.models.informative_drawings import (
    InformativeDrawingsGenerator,
    PatchGANDiscriminator,
)
from silhouette_svg.training.train import set_seed
from silhouette_svg.training.train_resnet import (
    InMemoryEdgeDataset,
    build_rich_augmentation,
    load_cleaned_pairs,
)


def prob_dice_loss(pred_prob: torch.Tensor, target_prob: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """Differentiable Soft Dice loss directly over [0, 1] stroke probability maps."""
    dims = (1, 2, 3)
    inter = (pred_prob * target_prob).sum(dim=dims)
    denom = pred_prob.sum(dim=dims) + target_prob.sum(dim=dims)
    return (1.0 - (2.0 * inter + smooth) / (denom + smooth)).mean()


def prob_boundary_metrics(
    pred_prob: torch.Tensor,
    target_prob: torch.Tensor,
    *,
    threshold: float = 0.45,
    tolerance_px: int = 3,
) -> tuple[float, float]:
    """Compute exact Dice and tolerance-aware Boundary F1 directly on [0, 1] probabilities."""
    preds = pred_prob.detach().float().cpu().numpy()
    targets = target_prob.detach().float().cpu().numpy()
    kernel = np.ones((2 * tolerance_px + 1, 2 * tolerance_px + 1), np.uint8)

    dices: list[float] = []
    f1s: list[float] = []
    for pr_map, gt_map in zip(preds, targets):
        pr_b = (pr_map[0] >= threshold).astype(np.uint8)
        gt_b = (gt_map[0] >= 0.5).astype(np.uint8)

        inter = float((pr_b & gt_b).sum())
        dices.append((2.0 * inter + 1e-6) / (float(pr_b.sum() + gt_b.sum()) + 1e-6))

        pr_d = cv2.dilate(pr_b, kernel)
        gt_d = cv2.dilate(gt_b, kernel)
        prec = float((pr_b & gt_d).sum()) / (float(pr_b.sum()) + 1e-6)
        rec = float((gt_b & pr_d).sum()) / (float(gt_b.sum()) + 1e-6)
        f1s.append((2.0 * prec * rec + 1e-6) / (prec + rec + 1e-6))

    return float(np.mean(dices)), float(np.mean(f1s))


def train_informative_patchgan(
    *,
    pretrained_path: Path | None = None,
    output_path: Path | None = None,
    epochs: int = 60,
    batch_size: int = 6,
    lr_g: float = 5e-5,
    lr_d: float = 1e-4,
    adv_weight: float = 0.05,
    l1_weight: float = 5.0,
    dice_weight: float = 1.5,
    seed: int = 42,
) -> Path:
    """Fine-tune pretrained InformativeDrawingsGenerator with conditional PatchGAN (LSGAN)."""
    set_seed(seed)
    device = resolve_device()
    use_amp = device.type == "cuda"

    init_ckpt = pretrained_path or (settings.checkpoints_dir / "informative_drawings_pretrained.pth")
    if not init_ckpt.exists():
        raise FileNotFoundError(f"Pretrained Informative Drawings checkpoint not found: {init_ckpt}")

    target_path = output_path or (settings.checkpoints_dir / "best_model_informative.pth")
    target_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    train_pairs, val_pairs = load_cleaned_pairs(
        settings.train_input_dir,
        settings.train_output_dir,
        val_ratio=0.15,
        seed=seed,
    )
    print(
        f"Prepared dataset in {time.perf_counter() - t0:.1f}s | "
        f"train={len(train_pairs)}, val={len(val_pairs)} | device={device} (amp={use_amp})",
        flush=True,
    )

    train_loader = DataLoader(
        InMemoryEdgeDataset(train_pairs, augmentation=build_rich_augmentation()),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=use_amp,
    )
    val_loader = DataLoader(
        InMemoryEdgeDataset(val_pairs, augmentation=None),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=use_amp,
    )

    generator = InformativeDrawingsGenerator(invert_output=True).to(device)
    pretrained_sd = torch.load(str(init_ckpt), map_location=device, weights_only=True)
    generator.load_state_dict(pretrained_sd)

    discriminator = PatchGANDiscriminator(input_nc=4, ndf=64).to(device)

    # Standard PatchGAN Adam betas=(0.5, 0.999)
    opt_g = torch.optim.Adam(generator.parameters(), lr=lr_g, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=lr_d, betas=(0.5, 0.999))
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=epochs, eta_min=5e-6)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=epochs, eta_min=5e-6)

    mse_loss = nn.MSELoss()
    l1_loss = nn.L1Loss()
    scaler_g = torch.amp.GradScaler("cuda", enabled=use_amp)
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Evaluate zero-shot baseline on val set before epoch 1
    generator.eval()
    zs_dices, zs_f1s = [], []
    with torch.inference_mode():
        for inputs, targets in val_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            preds = generator(inputs)
            d_val, f1_val = prob_boundary_metrics(preds, targets, threshold=0.25)
            zs_dices.append(d_val)
            zs_f1s.append(f1_val)
    print(
        f"Zero-shot baseline (t=0.25) | val_dice={np.mean(zs_dices):.3f} | "
        f"val_F1@3px={np.mean(zs_f1s):.3f}",
        flush=True,
    )

    best_f1 = -1.0
    best_epoch = 0
    t_train = time.perf_counter()

    for epoch in range(1, epochs + 1):
        generator.train()
        discriminator.train()
        loss_g_sum = 0.0
        loss_d_sum = 0.0

        for inputs, targets in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            # 1. Update PatchGAN Discriminator (LSGAN: real=1.0, fake=0.0)
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                with torch.no_grad():
                    fake_prob = generator(inputs)
                pred_real = discriminator(inputs, targets)
                pred_fake = discriminator(inputs, fake_prob.detach())
                loss_d_real = mse_loss(pred_real, torch.ones_like(pred_real))
                loss_d_fake = mse_loss(pred_fake, torch.zeros_like(pred_fake))
                loss_d = 0.5 * (loss_d_real + loss_d_fake)

            scaler_d.scale(loss_d).backward()
            scaler_d.step(opt_d)
            scaler_d.update()

            # 2. Update Generator (L1 + SoftDice + PatchGAN adversarial)
            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                fake_prob = generator(inputs)
                pred_fake_for_g = discriminator(inputs, fake_prob)
                loss_adv = mse_loss(pred_fake_for_g, torch.ones_like(pred_fake_for_g))
                loss_pix = l1_loss(fake_prob, targets)
                loss_dice = prob_dice_loss(fake_prob, targets)
                loss_g = l1_weight * loss_pix + dice_weight * loss_dice + adv_weight * loss_adv

            scaler_g.scale(loss_g).backward()
            scaler_g.unscale_(opt_g)
            torch.nn.utils.clip_grad_norm_(generator.parameters(), max_norm=1.0)
            scaler_g.step(opt_g)
            scaler_g.update()

            loss_g_sum += float(loss_g.item())
            loss_d_sum += float(loss_d.item())

        sched_g.step()
        sched_d.step()

        # Validation
        generator.eval()
        val_dices, val_f1s = [], []
        with torch.inference_mode():
            for inputs, targets in val_loader:
                inputs = inputs.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    preds = generator(inputs)
                d_val, f1_val = prob_boundary_metrics(preds, targets, threshold=0.45)
                val_dices.append(d_val)
                val_f1s.append(f1_val)

        avg_dice = float(np.mean(val_dices))
        avg_f1 = float(np.mean(val_f1s))

        if avg_f1 > best_f1:
            best_f1 = avg_f1
            best_epoch = epoch
            torch.save(
                {
                    "arch": "informative_drawings",
                    "invert_output": True,
                    "epoch": epoch,
                    "val_dice": avg_dice,
                    "val_f1_3px": avg_f1,
                    "state_dict": generator.state_dict(),
                },
                str(target_path),
            )

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"G={loss_g_sum / len(train_loader):.4f} | D={loss_d_sum / len(train_loader):.4f} | "
                f"val_dice={avg_dice:.3f} | val_F1@3px={avg_f1:.3f} "
                f"(best={best_f1:.3f} @ ep {best_epoch})",
                flush=True,
            )

    elapsed = time.perf_counter() - t_train
    print(
        f"Fine-tuning complete in {elapsed:.1f}s | Best val_F1@3px={best_f1:.3f} @ ep {best_epoch} | "
        f"Saved: {target_path}",
        flush=True,
    )
    return target_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Informative Drawings with PatchGAN.")
    parser.add_argument("--pretrained", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--lr-g", type=float, default=5e-5)
    parser.add_argument("--lr-d", type=float, default=1e-4)
    parser.add_argument("--adv-weight", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    train_informative_patchgan(
        pretrained_path=args.pretrained,
        output_path=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr_g=args.lr_g,
        lr_d=args.lr_d,
        adv_weight=args.adv_weight,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
