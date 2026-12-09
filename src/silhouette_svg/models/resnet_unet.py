"""Pretrained ResNet-34 U-Net with bilinear upsampling and full-res skip for sharp line art."""

from __future__ import annotations

from collections.abc import Iterator

import torch
import torch.nn as nn
from torchvision.models import ResNet34_Weights, resnet34

from silhouette_svg.models.unet import ConvBlock


class UpBlock(nn.Module):
    """Bilinear 2x upsampling + skip concatenation + double Conv3x3-BN-ReLU block."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class ResNet34UNet(nn.Module):
    """U-Net with ImageNet-pretrained ResNet-34 encoder and full-resolution skip connection.

    Expects RGB tensors normalized to [-1, 1] (compatible with shared input_transform) and
    outputs single-channel raw logits [B, 1, H, W] for BCEWithLogits + Soft Dice training.
    """

    output_mode: str = "logits"

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet34(weights=weights)

        # Full-resolution (512x512) lightweight stem to preserve 1-2px facial contour sharpness
        self.skip0 = ConvBlock(3, 32)

        # Pretrained ResNet-34 encoder stages
        self.enc0 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)  # 256x256, 64
        self.enc1 = nn.Sequential(backbone.maxpool, backbone.layer1)  # 128x128, 64
        self.enc2 = backbone.layer2  # 64x64, 128
        self.enc3 = backbone.layer3  # 32x32, 256
        self.enc4 = backbone.layer4  # 16x16, 512

        # Bilinear decoder stages (no checkerboard artifacts, fewer FLOPs than ConvTranspose2d)
        self.dec4 = UpBlock(512, 256, 256)  # 32x32
        self.dec3 = UpBlock(256, 128, 128)  # 64x64
        self.dec2 = UpBlock(128, 64, 64)  # 128x128
        self.dec1 = UpBlock(64, 64, 64)  # 256x256
        self.dec0 = UpBlock(64, 32, 32)  # 512x512

        self.output_conv = nn.Conv2d(32, 1, kernel_size=1)

        # ImageNet normalization buffers applied internally from [-1, 1] input
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def encoder_parameters(self) -> Iterator[nn.Parameter]:
        for module in (self.enc0, self.enc1, self.enc2, self.enc3, self.enc4):
            yield from module.parameters()

    def decoder_parameters(self) -> Iterator[nn.Parameter]:
        for module in (self.skip0, self.dec4, self.dec3, self.dec2, self.dec1, self.dec0, self.output_conv):
            yield from module.parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Convert [-1, 1] -> [0, 1] -> ImageNet-normalized
        x_01 = (x + 1.0) * 0.5
        x_norm = (x_01 - self.imagenet_mean) / self.imagenet_std

        s0 = self.skip0(x_norm)
        s1 = self.enc0(x_norm)
        s2 = self.enc1(s1)
        s3 = self.enc2(s2)
        s4 = self.enc3(s3)
        b = self.enc4(s4)

        d = self.dec4(b, s4)
        d = self.dec3(d, s3)
        d = self.dec2(d, s2)
        d = self.dec1(d, s1)
        d = self.dec0(d, s0)
        return self.output_conv(d)
