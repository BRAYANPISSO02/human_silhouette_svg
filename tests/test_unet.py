"""Tests for UNet architecture, output contracts, and checkpoint compatibility."""

from __future__ import annotations

import subprocess
import sys
import unittest

import torch

from silhouette_svg.config import settings
from silhouette_svg.models.informative_drawings import (
    InformativeDrawingsGenerator,
    PatchGANDiscriminator,
)
from silhouette_svg.models.resnet_unet import ResNet34UNet
from silhouette_svg.models.unet import UNet, load_unet_model


class TestUNet(unittest.TestCase):
    def test_informative_drawings_and_patchgan_shapes(self) -> None:
        gen = InformativeDrawingsGenerator().eval()
        disc = PatchGANDiscriminator().eval()
        self.assertEqual(gen.output_mode, "prob")

        rgb = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            prob = gen(rgb)
            patch_scores = disc(rgb, prob)

        self.assertEqual(tuple(prob.shape), (2, 1, 64, 64))
        self.assertGreaterEqual(float(prob.min()), 0.0)
        self.assertLessEqual(float(prob.max()), 1.0)
        self.assertEqual(patch_scores.shape[:2], (2, 1))

    def test_resnet34_unet_forward_shape_and_logits_mode(self) -> None:
        model = ResNet34UNet(pretrained=False).eval()
        self.assertEqual(model.output_mode, "logits")
        batch = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            logits = model(batch)
        self.assertEqual(tuple(logits.shape), (2, 1, 64, 64))

    def test_forward_shape_and_range(self) -> None:
        model = UNet().eval()
        batch = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            output = model(batch)

        self.assertEqual(tuple(output.shape), (2, 1, 64, 64))
        self.assertGreaterEqual(float(output.min()), -1.0)
        self.assertLessEqual(float(output.max()), 1.0)

    def test_unet_module_does_not_import_training_or_gui_deps(self) -> None:
        code = (
            "import sys; "
            "import silhouette_svg.models.unet; "
            "import silhouette_svg.pipeline.runner; "
            "assert 'albumentations' not in sys.modules; "
            "assert 'tkinter' not in sys.modules"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, msg=result.stderr)

    @unittest.skipUnless(settings.best_model_path.exists(), "best_model.pth not present locally")
    def test_existing_best_model_checkpoint_loads_cleanly(self) -> None:
        model = load_unet_model(checkpoint_path=settings.best_model_path, device="cpu")
        sample = torch.zeros(1, 3, 64, 64)
        with torch.no_grad():
            output = model(sample)
        self.assertEqual(tuple(output.shape), (1, 1, 64, 64))


if __name__ == "__main__":
    unittest.main()
