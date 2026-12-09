"""Tensor transforms shared between training and inference."""

from __future__ import annotations

import numpy as np
import torch
from torchvision import transforms

input_transform = transforms.Compose(
    [
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ]
)

output_transform = transforms.Compose(
    [
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ]
)


def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """Revert [-1, 1] normalization and convert a model output tensor to a uint8 [H, W] image."""
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)

    scaled = torch.clamp(tensor * 0.5 + 0.5, 0.0, 1.0)
    image = scaled.squeeze(0).detach().cpu().numpy()
    return (image * 255.0).astype(np.uint8)
