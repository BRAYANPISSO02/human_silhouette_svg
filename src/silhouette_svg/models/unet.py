"""U-Net architecture for RGB photo-to-line-art translation."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from silhouette_svg.config import resolve_device, settings


class ConvBlock(nn.Module):
    """Basic building block: two consecutive Conv3x3 -> BatchNorm -> ReLU layers."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class EncoderBlock(nn.Module):
    """Encoder stage returning both full-resolution skip features and 2x pooled output."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = ConvBlock(in_channels, out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.conv(x)
        pooled = self.pool(features)
        return features, pooled


class DecoderBlock(nn.Module):
    """Decoder stage: 2x transposed convolution, skip concatenation, and ConvBlock."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_channels, in_channels, kernel_size=2, stride=2)
        self.conv = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """Symmetric U-Net mapping segmented RGB photos [B, 3, H, W] to grayscale line art [B, 1, H, W]."""

    output_mode: str = "tanh"

    def __init__(self) -> None:
        super().__init__()

        # Encoder
        self.enc1 = EncoderBlock(3, 64)
        self.enc2 = EncoderBlock(64, 128)
        self.enc3 = EncoderBlock(128, 256)
        self.enc4 = EncoderBlock(256, 512)

        # Bottleneck
        self.bottleneck = ConvBlock(512, 1024)

        # Decoder
        self.dec4 = DecoderBlock(1024, 512, 512)
        self.dec3 = DecoderBlock(512, 256, 256)
        self.dec2 = DecoderBlock(256, 128, 128)
        self.dec1 = DecoderBlock(128, 64, 64)

        # Output head
        self.output_conv = nn.Conv2d(64, 1, kernel_size=1)
        self.tanh = nn.Tanh()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip1, x = self.enc1(x)
        skip2, x = self.enc2(x)
        skip3, x = self.enc3(x)
        skip4, x = self.enc4(x)

        x = self.bottleneck(x)

        x = self.dec4(x, skip4)
        x = self.dec3(x, skip3)
        x = self.dec2(x, skip2)
        x = self.dec1(x, skip1)

        x = self.output_conv(x)
        return self.tanh(x)


def load_unet_model(
    checkpoint_path: str | Path | None = None,
    device: str | torch.device | None = None,
) -> nn.Module:
    """Instantiate the matching U-Net architecture (legacy UNet or ResNet34UNet) and load weights."""
    target_device = resolve_device(device)
    weights_path = Path(checkpoint_path) if checkpoint_path else settings.best_model_path

    if not weights_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at: {weights_path}")

    payload = torch.load(str(weights_path), map_location=target_device, weights_only=True)

    if isinstance(payload, dict) and payload.get("arch") == "informative_drawings":
        from silhouette_svg.models.informative_drawings import InformativeDrawingsGenerator

        model: nn.Module = InformativeDrawingsGenerator(
            invert_output=bool(payload.get("invert_output", True)),
        ).to(target_device)
        model.load_state_dict(payload["state_dict"])
    elif isinstance(payload, dict) and payload.get("arch") == "resnet34_unet":
        from silhouette_svg.models.resnet_unet import ResNet34UNet

        model = ResNet34UNet(pretrained=False).to(target_device)
        model.load_state_dict(payload["state_dict"])
    else:
        state_dict = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
        if any(key.startswith("model0.") for key in state_dict):
            from silhouette_svg.models.informative_drawings import InformativeDrawingsGenerator

            model = InformativeDrawingsGenerator().to(target_device)
            model.default_prob_threshold = 0.16  # type: ignore[attr-defined]
        elif any(key.startswith("skip0.") or key.startswith("enc0.") for key in state_dict):
            from silhouette_svg.models.resnet_unet import ResNet34UNet

            model = ResNet34UNet(pretrained=False).to(target_device)
        else:
            model = UNet().to(target_device)
        model.load_state_dict(state_dict)

    model.eval()
    return model
