"""Training dataset, losses, and loop for U-Net silhouette translation."""

from silhouette_svg.training.dataset import SilhouetteDataset, build_train_augmentation
from silhouette_svg.training.losses import CombinedLoss, PerceptualLoss

__all__ = [
    "CombinedLoss",
    "PerceptualLoss",
    "SilhouetteDataset",
    "build_train_augmentation",
]
