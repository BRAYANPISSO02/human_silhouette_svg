"""CLI training loop, validation, checkpointing, and reproducible seeding for U-Net."""

from __future__ import annotations

import argparse
import random
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from silhouette_svg.config import resolve_device, settings
from silhouette_svg.models.unet import UNet
from silhouette_svg.pipeline.transforms import input_transform, output_transform
from silhouette_svg.training.dataset import SilhouetteDataset, build_train_augmentation
from silhouette_svg.training.losses import CombinedLoss

CHECKPOINT_PATTERN = re.compile(r"^checkpoint_epoch_(\d+)\.pth$")


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters and execution knobs for U-Net training."""

    batch_size: int = 8
    epochs: int = 500
    lr: float = 1e-3
    perceptual_weight: float = 0.1
    scheduler_factor: float = 0.1
    scheduler_patience: int = 4
    early_stopping_patience: int = 10
    save_every: int = 5
    num_workers: int = 0
    seed: int = 42
    resume: bool = True
    device: str | None = None


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_latest_checkpoint(checkpoint_dir: str | Path) -> Path | None:
    """Return the checkpoint file with the highest epoch number, or None if absent."""
    directory = Path(checkpoint_dir)
    if not directory.exists():
        return None

    matched: list[tuple[int, Path]] = []
    for path in directory.iterdir():
        match = CHECKPOINT_PATTERN.match(path.name)
        if match:
            matched.append((int(match.group(1)), path))

    if not matched:
        return None

    matched.sort(key=lambda item: item[0])
    return matched[-1][1]


def load_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau | None = None,
) -> tuple[int, float]:
    """Restore model, optimizer, and optional scheduler state from a periodic checkpoint."""
    checkpoint = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    start_epoch = int(checkpoint["epoch"])
    best_val_loss = float(checkpoint.get("best_validation_loss", float("inf")))

    print(f"Checkpoint loaded: {checkpoint_path}")
    print(f"Resuming from epoch {start_epoch}")
    return start_epoch, best_val_loss


def validate(
    model: nn.Module,
    validation_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Evaluate average validation loss without computing gradients."""
    model.eval()
    validation_loss = 0.0
    with torch.no_grad():
        for inputs, targets in validation_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            validation_loss += float(loss.item())

    return validation_loss / len(validation_loader)


def train(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    device: torch.device,
    config: TrainConfig,
    start_epoch: int = 0,
    best_validation_loss: float = float("inf"),
    checkpoints_dir: Path | None = None,
    best_model_path: Path | None = None,
    final_model_path: Path | None = None,
) -> dict[str, float | int]:
    """Run the U-Net training loop with validation, LR scheduling, early stopping, and checkpoints."""
    ckpt_dir = checkpoints_dir or settings.checkpoints_dir
    best_path = best_model_path or settings.best_model_path
    final_path = final_model_path or settings.final_model_path

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path.parent.mkdir(parents=True, exist_ok=True)
    final_path.parent.mkdir(parents=True, exist_ok=True)

    epochs_without_improvement = 0
    last_epoch = start_epoch
    last_train_loss = float("inf")
    last_val_loss = best_validation_loss

    for epoch in range(start_epoch, config.epochs):
        model.train()
        epoch_loss = 0.0

        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item())

        average_loss = epoch_loss / len(train_loader)
        validation_loss = validate(model, validation_loader, criterion, device)
        scheduler.step(validation_loss)

        current_lr = optimizer.param_groups[0]["lr"]
        last_epoch = epoch + 1
        last_train_loss = average_loss
        last_val_loss = validation_loss

        print(
            f"Epoch {last_epoch}/{config.epochs} | "
            f"LR: {current_lr:.6g} | "
            f"Train Loss: {average_loss:.6f} | "
            f"Validation Loss: {validation_loss:.6f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            epochs_without_improvement = 0
            torch.save(model.state_dict(), str(best_path))
            print(f"New best model saved: {best_path}")
        else:
            epochs_without_improvement += 1

        if last_epoch % config.save_every == 0:
            checkpoint_path = ckpt_dir / f"checkpoint_epoch_{last_epoch}.pth"
            torch.save(
                {
                    "epoch": last_epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "loss": average_loss,
                    "best_validation_loss": best_validation_loss,
                },
                str(checkpoint_path),
            )
            print(f"Checkpoint saved: {checkpoint_path}")

        if epochs_without_improvement >= config.early_stopping_patience:
            print(f"Early stopping triggered after {last_epoch} epochs.")
            break

    torch.save(model.state_dict(), str(final_path))
    print(f"Final model saved: {final_path}")

    return {
        "epochs_completed": last_epoch,
        "last_train_loss": last_train_loss,
        "last_validation_loss": last_val_loss,
        "best_validation_loss": best_validation_loss,
    }


def parse_args(argv: list[str] | None = None) -> TrainConfig:
    """Parse CLI flags into a validated TrainConfig."""
    parser = argparse.ArgumentParser(description="Train the U-Net silhouette model.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--perceptual-weight", type=float, default=0.1)
    parser.add_argument("--scheduler-factor", type=float, default=0.1)
    parser.add_argument("--scheduler-patience", type=int, default=4)
    parser.add_argument("--early-stopping-patience", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoints.")
    parser.add_argument("--device", type=str, default=None, help="Override device (auto|cuda|cpu).")
    args = parser.parse_args(argv)

    if args.scheduler_patience >= args.early_stopping_patience:
        print(
            "[WARNING] scheduler_patience >= early_stopping_patience: "
            "early stopping may trigger before ReduceLROnPlateau decays the learning rate."
        )

    return TrainConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        perceptual_weight=args.perceptual_weight,
        scheduler_factor=args.scheduler_factor,
        scheduler_patience=args.scheduler_patience,
        early_stopping_patience=args.early_stopping_patience,
        save_every=args.save_every,
        num_workers=args.num_workers,
        seed=args.seed,
        resume=not args.no_resume,
        device=args.device,
    )


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for training U-Net."""
    config = parse_args(argv)
    set_seed(config.seed)

    device = resolve_device(config.device)
    print(f"Using device: {device} | seed={config.seed}")

    train_dataset = SilhouetteDataset(
        input_dir=settings.train_input_dir,
        output_dir=settings.train_output_dir,
        input_transform=input_transform,
        output_transform=output_transform,
        augmentation=build_train_augmentation(),
    )
    print(f"Training images: {len(train_dataset)}")

    validation_dataset = SilhouetteDataset(
        input_dir=settings.validation_input_dir,
        output_dir=settings.validation_output_dir,
        input_transform=input_transform,
        output_transform=output_transform,
        augmentation=None,
    )
    print(f"Validation images: {len(validation_dataset)}")

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
    )
    validation_loader = DataLoader(
        dataset=validation_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
    )

    model = UNet().to(device)
    criterion = CombinedLoss(perceptual_weight=config.perceptual_weight).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config.scheduler_factor,
        patience=config.scheduler_patience,
    )

    start_epoch = 0
    best_val_loss = float("inf")
    if config.resume:
        latest = get_latest_checkpoint(settings.checkpoints_dir)
        if latest is not None:
            start_epoch, best_val_loss = load_checkpoint(
                latest,
                model=model,
                optimizer=optimizer,
                device=device,
                scheduler=scheduler,
            )

    train(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        config=config,
        start_epoch=start_epoch,
        best_validation_loss=best_val_loss,
    )


if __name__ == "__main__":
    main()
