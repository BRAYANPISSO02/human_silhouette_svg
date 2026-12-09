"""Neural network architectures and model loaders."""

from silhouette_svg.models.informative_drawings import (
    InformativeDrawingsGenerator,
    PatchGANDiscriminator,
    ResidualBlock,
)
from silhouette_svg.models.resnet_unet import ResNet34UNet, UpBlock
from silhouette_svg.models.unet import (
    ConvBlock,
    DecoderBlock,
    EncoderBlock,
    UNet,
    load_unet_model,
)

__all__ = [
    "ConvBlock",
    "DecoderBlock",
    "EncoderBlock",
    "InformativeDrawingsGenerator",
    "PatchGANDiscriminator",
    "ResNet34UNet",
    "ResidualBlock",
    "UNet",
    "UpBlock",
    "load_unet_model",
]
