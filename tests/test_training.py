"""Tests for training utilities, CLI defaults, checkpoint discovery, and dataset pairing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from silhouette_svg.training.dataset import SilhouetteDataset
from silhouette_svg.training.losses import EdgeBCEDiceLoss
from silhouette_svg.training.train import get_latest_checkpoint, parse_args, set_seed


class TestTrainingUtilities(unittest.TestCase):
    def test_default_scheduler_patience_is_lower_than_early_stopping(self) -> None:
        cfg = parse_args([])
        self.assertLess(cfg.scheduler_patience, cfg.early_stopping_patience)

    def test_get_latest_checkpoint_uses_numeric_epoch_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt_dir = Path(tmp_dir)
            for epoch in (5, 10, 2, 25):
                (ckpt_dir / f"checkpoint_epoch_{epoch}.pth").write_bytes(b"")
            (ckpt_dir / "best_model.pth").write_bytes(b"")

            latest = get_latest_checkpoint(ckpt_dir)
            self.assertIsNotNone(latest)
            assert latest is not None
            self.assertEqual(latest.name, "checkpoint_epoch_25.pth")

    def test_set_seed_is_reproducible(self) -> None:
        set_seed(123)
        a = torch.randn(4, 4)
        set_seed(123)
        b = torch.randn(4, 4)
        self.assertTrue(torch.equal(a, b))

    def test_dataset_pairs_matching_pngs_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            in_dir = root / "in"
            out_dir = root / "out"
            in_dir.mkdir()
            out_dir.mkdir()

            Image.new("RGB", (32, 32), (10, 20, 30)).save(in_dir / "sample_1.png")
            Image.new("L", (32, 32), 255).save(out_dir / "sample_1.png")
            # Unpaired / non-png files should be ignored
            Image.new("RGB", (32, 32), (0, 0, 0)).save(in_dir / "orphan.png")
            (in_dir / "notes.txt").write_text("ignore", encoding="utf-8")

            ds = SilhouetteDataset(in_dir, out_dir)
            self.assertEqual(len(ds), 1)
            img, target = ds[0]
            self.assertEqual(img.size, (32, 32))
            self.assertEqual(target.size, (32, 32))

    def test_edge_bce_dice_loss_returns_finite_scalar_with_grad(self) -> None:
        criterion = EdgeBCEDiceLoss(pos_weight=10.0, dice_weight=1.5)
        logits = torch.randn(2, 1, 32, 32, requires_grad=True)
        target = (torch.rand(2, 1, 32, 32) > 0.9).float()
        loss = criterion(logits, target)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(logits.grad)


if __name__ == "__main__":
    unittest.main()
