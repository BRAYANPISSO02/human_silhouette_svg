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


class SoftDiceLoss(nn.Module):
    """Differentiable Soft Dice loss over stroke probability maps in [0, 1]."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target_prob: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        intersection = (probs * target_prob).sum(dim=dims)
        denom = probs.sum(dim=dims) + target_prob.sum(dim=dims)
        dice = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        return (1.0 - dice).mean()


class EdgeBCEDiceLoss(nn.Module):
    """Imbalance-aware loss combining pos-weighted BCEWithLogits and Soft Dice for thin line art."""

    def __init__(
        self,
        pos_weight: float = 12.0,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor([pos_weight], dtype=torch.float32))
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.dice_loss = SoftDiceLoss(smooth=1.0)

    def forward(self, logits: torch.Tensor, target_prob: torch.Tensor) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits,
            target_prob,
            pos_weight=self.pos_weight.to(logits.device, dtype=logits.dtype),
        )
        dice = self.dice_loss(logits, target_prob)
        return self.bce_weight * bce + self.dice_weight * dice
