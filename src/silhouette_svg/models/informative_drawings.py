"""Informative Drawings generator (Chan et al., CVPR 2022) and 70x70 PatchGAN discriminator."""

from __future__ import annotations

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Reflection-padded residual block with InstanceNorm2d matching upstream informative-drawings."""

    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_features, in_features, kernel_size=3),
            nn.InstanceNorm2d(in_features),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_features, in_features, kernel_size=3),
            nn.InstanceNorm2d(in_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv_block(x)


class InformativeDrawingsGenerator(nn.Module):
    """CycleGAN/ResNet-style line-art generator compatible with Informative Drawings checkpoints.

    Expects RGB tensors normalized to [-1, 1] (shared input_transform), converts internally to
    [0, 1] for upstream weight compatibility, and returns stroke probabilities in [0, 1]
    where 1.0 = foreground stroke and 0.0 = background (black).
    """

    output_mode: str = "prob"

    def __init__(
        self,
        input_nc: int = 3,
        output_nc: int = 1,
        n_residual_blocks: int = 3,
        *,
        invert_output: bool = True,
    ) -> None:
        super().__init__()
        self.invert_output = invert_output

        # Initial 7x7 conv block
        self.model0 = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc, 64, kernel_size=7),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # Downsampling (512 -> 256 -> 128)
        self.model1 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(256),
            nn.ReLU(inplace=True),
        )

        # Residual bottleneck blocks
        self.model2 = nn.Sequential(*(ResidualBlock(256) for _ in range(n_residual_blocks)))

        # Upsampling (128 -> 256 -> 512)
        self.model3 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # Output 7x7 conv + Sigmoid (raw upstream output: 0=ink stroke, 1=white paper)
        self.model4 = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, output_nc, kernel_size=7),
            nn.Sigmoid(),
        )

    def forward_raw(self, x_01: torch.Tensor) -> torch.Tensor:
        """Forward pass on [0, 1] RGB input returning raw upstream Sigmoid output."""
        x = self.model0(x_01)
        x = self.model1(x)
        x = self.model2(x)
        x = self.model3(x)
        return self.model4(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass on [-1, 1] RGB input returning stroke probability in [0, 1] (1=stroke)."""
        x_01 = torch.clamp((x + 1.0) * 0.5, 0.0, 1.0)
        raw = self.forward_raw(x_01)
        return (1.0 - raw) if self.invert_output else raw


class PatchGANDiscriminator(nn.Module):
    """Conditional 70x70 PatchGAN discriminator (Isola et al., CVPR 2017) for sharp stroke realism.

    Receives concatenated [input_rgb (3ch), line_art_prob (1ch)] -> [B, 4, H, W] and predicts
    a spatial grid of patch realism scores (trained with Least-Squares GAN / MSE loss).
    """

    def __init__(self, input_nc: int = 4, ndf: int = 64) -> None:
        super().__init__()
        self.model = nn.Sequential(
            # Layer 1: no normalization
            nn.Conv2d(input_nc, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # Layer 2
            nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # Layer 3
            nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # Layer 4 (stride=1 -> 70x70 receptive field)
            nn.Conv2d(ndf * 4, ndf * 8, kernel_size=4, stride=1, padding=1, bias=False),
            nn.InstanceNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            # Output patch map
            nn.Conv2d(ndf * 8, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, input_rgb: torch.Tensor, line_art: torch.Tensor) -> torch.Tensor:
        pair = torch.cat([input_rgb, line_art], dim=1)
        return self.model(pair)
