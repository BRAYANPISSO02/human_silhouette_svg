"""Paired silhouette dataset and synchronized data augmentations."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import albumentations as A
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def build_train_augmentation() -> A.Compose:
    """Build synchronized geometric and photometric augmentations for training pairs."""
    return A.Compose(
        [
            A.Rotate(limit=10, p=0.5),
            A.Affine(
                scale=(0.9, 1.1),
                translate_percent=(-0.05, 0.05),
                p=0.5,
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.15,
                contrast_limit=0.15,
                p=0.5,
            ),
        ]
    )


class SilhouetteDataset(Dataset):
    """Dataset of paired segmented RGB photos and grayscale line-art targets."""

    def __init__(
        self,
        input_dir: str | Path,
        output_dir: str | Path,
        input_transform: Callable[[Image.Image], torch.Tensor] | None = None,
        output_transform: Callable[[Image.Image], torch.Tensor] | None = None,
        augmentation: A.BasicTransform | None = None,
    ) -> None:
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.input_transform = input_transform
        self.output_transform = output_transform
        self.augmentation = augmentation

        if not self.input_dir.exists():
            raise FileNotFoundError(f"Input dataset directory not found: {self.input_dir}")
        if not self.output_dir.exists():
            raise FileNotFoundError(f"Output dataset directory not found: {self.output_dir}")

        self.images = sorted(
            path.name
            for path in self.input_dir.iterdir()
            if path.suffix.lower() == ".png" and (self.output_dir / path.name).exists()
        )
        if not self.images:
            raise ValueError(
                f"No matching .png pairs found between {self.input_dir} and {self.output_dir}"
            )

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor | Image.Image, torch.Tensor | Image.Image]:
        image_name = self.images[index]
        input_path = self.input_dir / image_name
        output_path = self.output_dir / image_name

        input_np = np.array(Image.open(input_path).convert("RGB"))
        target_np = np.array(Image.open(output_path).convert("L"))

        if self.augmentation is not None:
            augmented = self.augmentation(image=input_np, mask=target_np)
            input_np = augmented["image"]
            target_np = augmented["mask"]

        input_pil = Image.fromarray(input_np)
        target_pil = Image.fromarray(target_np)

        input_item: torch.Tensor | Image.Image = (
            self.input_transform(input_pil) if self.input_transform is not None else input_pil
        )
        target_item: torch.Tensor | Image.Image = (
            self.output_transform(target_pil) if self.output_transform is not None else target_pil
        )
        return input_item, target_item
