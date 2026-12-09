"""AMP fp16 trainer for ResNet34UNet with on-the-fly target hygiene and Boundary F1 evaluation."""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from silhouette_svg.config import resolve_device, settings
from silhouette_svg.models.resnet_unet import ResNet34UNet
from silhouette_svg.pipeline.postprocess import thin_binary
from silhouette_svg.pipeline.transforms import input_transform
from silhouette_svg.training.losses import EdgeBCEDiceLoss
from silhouette_svg.training.train import set_seed

KNOWN_DUPLICATES = {"imagen_30.png"}


def clean_and_standardize_target(
    input_rgb: np.ndarray,
    target_gray: np.ndarray,
    *,
    mask_margin: int = 19,
    threshold: int = 65,
) -> np.ndarray:
    """Remove rectangular frame artifacts outside subject silhouette and normalize stroke width."""
    subject = (input_rgb.max(axis=2) > 5).astype(np.uint8)
    allowed = cv2.dilate(subject, np.ones((mask_margin, mask_margin), np.uint8)) > 0
    cleaned = np.where(allowed, target_gray, 0).astype(np.uint8)

    binary = (cleaned >= threshold).astype(np.uint8) * 255
    skeleton = thin_binary(binary)
    stroke_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    standardized = cv2.dilate(skeleton, stroke_kernel, iterations=1)
    return standardized


def build_rich_augmentation() -> A.Compose:
    """Synchronized geometric + photometric augmentations including horizontal flip."""
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.Rotate(
                limit=15,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=0,
                p=0.6,
            ),
            A.Affine(
                scale=(0.85, 1.15),
                translate_percent=(-0.06, 0.06),
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=0,
                p=0.6,
            ),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.6),
            A.HueSaturationValue(
                hue_shift_limit=10,
                sat_shift_limit=20,
                val_shift_limit=15,
                p=0.4,
            ),
        ]
    )


class InMemoryEdgeDataset(Dataset):
    """Fast in-memory dataset of cleaned (RGB input, standardized binary edge target) pairs."""

    def __init__(
        self,
        pairs: list[tuple[np.ndarray, np.ndarray]],
        augmentation: A.BasicTransform | None = None,
    ) -> None:
        self.pairs = pairs
        self.augmentation = augmentation

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_np, tgt_np = self.pairs[index]
        if self.augmentation is not None:
            augmented = self.augmentation(image=img_np, mask=tgt_np)
            img_np = augmented["image"]
            tgt_np = augmented["mask"]

        img_tensor = input_transform(Image.fromarray(img_np))
        tgt_tensor = torch.from_numpy((tgt_np > 127).astype(np.float32)).unsqueeze(0)
        return img_tensor, tgt_tensor


def compute_boundary_metrics(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    prob_threshold: float = 0.45,
    tolerance_px: int = 3,
) -> tuple[float, float]:
    """Compute batch-averaged exact Dice and tolerance-aware Boundary F1."""
    probs = torch.sigmoid(logits.float()).detach().cpu().numpy()
    targets = target.detach().cpu().numpy()
    kernel = np.ones((2 * tolerance_px + 1, 2 * tolerance_px + 1), np.uint8)

    dices: list[float] = []
    f1s: list[float] = []
    for pred_map, gt_map in zip(probs, targets):
        pr_b = (pred_map[0] >= prob_threshold).astype(np.uint8)
        gt_b = (gt_map[0] >= 0.5).astype(np.uint8)

        inter = float((pr_b & gt_b).sum())
        dices.append((2.0 * inter + 1e-6) / (float(pr_b.sum() + gt_b.sum()) + 1e-6))

        pr_d = cv2.dilate(pr_b, kernel)
        gt_d = cv2.dilate(gt_b, kernel)
        prec = float((pr_b & gt_d).sum()) / (float(pr_b.sum()) + 1e-6)
        rec = float((gt_b & pr_d).sum()) / (float(gt_b.sum()) + 1e-6)
        f1s.append((2.0 * prec * rec + 1e-6) / (prec + rec + 1e-6))

    return float(np.mean(dices)), float(np.mean(f1s))


def load_cleaned_pairs(
    input_dir: Path,
    output_dir: Path,
    *,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray]]]:
    """Load, deduplicate, standardize targets on the fly, and split deterministically."""
    names = sorted(
        p.name
        for p in input_dir.iterdir()
        if p.suffix.lower() == ".png"
        and p.name not in KNOWN_DUPLICATES
        and (output_dir / p.name).exists()
    )
    if len(names) < 4:
        raise ValueError(f"Expected at least 4 paired PNGs in {input_dir} and {output_dir}.")

    rng = random.Random(seed)
    rng.shuffle(names)
    val_count = max(1, int(round(len(names) * val_ratio)))
    val_names = set(names[:val_count])

    train_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    val_pairs: list[tuple[np.ndarray, np.ndarray]] = []

    for name in names:
        img_rgb = np.array(Image.open(input_dir / name).convert("RGB"))
        tgt_l = np.array(Image.open(output_dir / name).convert("L"))
        tgt_std = clean_and_standardize_target(img_rgb, tgt_l)
        pair = (img_rgb, tgt_std)
        if name in val_names:
            val_pairs.append(pair)
        else:
            train_pairs.append(pair)

    return train_pairs, val_pairs


def train_resnet(
    *,
    epochs: int = 100,
    batch_size: int = 6,
    encoder_lr: float = 1e-4,
    decoder_lr: float = 5e-4,
    pos_weight: float = 10.0,
    dice_weight: float = 1.5,
    seed: int = 42,
    output_path: Path | None = None,
) -> Path:
    """Train ResNet34UNet with AMP fp16 and save the best Boundary-F1 checkpoint."""
    set_seed(seed)
    device = resolve_device()
    use_amp = device.type == "cuda"
    target_path = output_path or (settings.checkpoints_dir / "best_model_resnet34.pth")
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

    model = ResNet34UNet(pretrained=True).to(device)
    criterion = EdgeBCEDiceLoss(pos_weight=pos_weight, bce_weight=1.0, dice_weight=dice_weight).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.encoder_parameters()), "lr": encoder_lr},
            {"params": list(model.decoder_parameters()), "lr": decoder_lr},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1 = -1.0
    best_epoch = 0
    t_train = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for inputs, targets in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(inputs)
                loss = criterion(logits, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.item())

        scheduler.step()
        avg_train_loss = train_loss / len(train_loader)

        # Validation
        model.eval()
        val_loss = 0.0
        val_dices: list[float] = []
        val_f1s: list[float] = []
        with torch.inference_mode():
            for inputs, targets in val_loader:
                inputs = inputs.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(inputs)
                    loss = criterion(logits, targets)
                val_loss += float(loss.item())
                d_val, f1_val = compute_boundary_metrics(logits, targets)
                val_dices.append(d_val)
                val_f1s.append(f1_val)

        avg_val_loss = val_loss / len(val_loader)
        avg_dice = float(np.mean(val_dices))
        avg_f1 = float(np.mean(val_f1s))

        if avg_f1 > best_f1:
            best_f1 = avg_f1
            best_epoch = epoch
            torch.save(
                {
                    "arch": "resnet34_unet",
                    "epoch": epoch,
                    "val_loss": avg_val_loss,
                    "val_dice": avg_dice,
                    "val_f1_3px": avg_f1,
                    "state_dict": model.state_dict(),
                },
                str(target_path),
            )

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"train_loss={avg_train_loss:.4f} | val_loss={avg_val_loss:.4f} | "
                f"val_dice={avg_dice:.3f} | val_F1@3px={avg_f1:.3f} "
                f"(best={best_f1:.3f} @ ep {best_epoch})",
                flush=True,
            )

    elapsed = time.perf_counter() - t_train
    print(
        f"Training complete in {elapsed:.1f}s | Best val_F1@3px={best_f1:.3f} @ epoch {best_epoch} | "
        f"Saved: {target_path}",
        flush=True,
    )
    return target_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train pretrained ResNet34UNet with BCE+Dice loss.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--encoder-lr", type=float, default=1e-4)
    parser.add_argument("--decoder-lr", type=float, default=5e-4)
    parser.add_argument("--pos-weight", type=float, default=10.0)
    parser.add_argument("--dice-weight", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    train_resnet(
        epochs=args.epochs,
        batch_size=args.batch_size,
        encoder_lr=args.encoder_lr,
        decoder_lr=args.decoder_lr,
        pos_weight=args.pos_weight,
        dice_weight=args.dice_weight,
        seed=args.seed,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
