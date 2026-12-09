"""Pixel-wise and VGG-19 perceptual losses for silhouette line-art training."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import VGG19_Weights, vgg19


class PerceptualLoss(nn.Module):
    """Feature-space L1 loss computed using the first 16 frozen layers of VGG-19."""

    def __init__(self, weights: VGG19_Weights | None = VGG19_Weights.IMAGENET1K_V1) -> None:
        super().__init__()
        vgg = vgg19(weights=weights).features
        self.feature_extractor = nn.Sequential(*list(vgg.children())[:16])
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        self.feature_extractor.eval()

        self.criterion = nn.L1Loss()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode: bool = True) -> PerceptualLoss:
        """Keep the frozen VGG feature extractor in eval mode even when parent calls .train()."""
        super().train(mode)
        self.feature_extractor.eval()
        return self

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_rgb = (prediction.repeat(1, 3, 1, 1) + 1.0) / 2.0
        target_rgb = (target.repeat(1, 3, 1, 1) + 1.0) / 2.0

        pred_norm = (pred_rgb - self.mean) / self.std
        target_norm = (target_rgb - self.mean) / self.std

        pred_features = self.feature_extractor(pred_norm)
        target_features = self.feature_extractor(target_norm)
        return self.criterion(pred_features, target_features)


class CombinedLoss(nn.Module):
    """Weighted sum of pixel-space L1 loss and VGG-19 perceptual loss."""

    def __init__(
        self,
        perceptual_weight: float = 0.1,
        vgg_weights: VGG19_Weights | None = VGG19_Weights.IMAGENET1K_V1,
    ) -> None:
        super().__init__()
        self.l1_loss = nn.L1Loss()
        self.perceptual_loss = PerceptualLoss(weights=vgg_weights)
        self.perceptual_weight = perceptual_weight

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        l1 = self.l1_loss(prediction, target)
        perceptual = self.perceptual_loss(prediction, target)
        return l1 + self.perceptual_weight * perceptual
