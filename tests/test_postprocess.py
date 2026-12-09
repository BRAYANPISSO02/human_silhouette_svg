"""Tests for postprocessing morphology and aspect-ratio-preserving letterboxing."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from silhouette_svg.pipeline.postprocess import postprocess, zhang_suen_thinning
from silhouette_svg.pipeline.segmentation import resize_image, segment_with_points


class TestPostprocessAndSegmentation(unittest.TestCase):
    def test_resize_image_preserves_aspect_ratio_with_black_padding(self) -> None:
        wide_image = np.full((100, 200, 3), 255, dtype=np.uint8)
        canvas = resize_image(wide_image, target_size=64)

        self.assertEqual(canvas.shape, (64, 64, 3))
        # Top and bottom letterbox bands should be black (0)
        self.assertEqual(int(canvas[0, 32].sum()), 0)
        self.assertEqual(int(canvas[63, 32].sum()), 0)
        # Center row should contain the resized white content
        self.assertEqual(int(canvas[32, 32, 0]), 255)

    def test_postprocess_returns_clean_binary_image_and_drops_small_noise(self) -> None:
        # Dark background (-1) with a thick white stroke (+1) and tiny isolated noise dot
        canvas = torch.full((1, 1, 128, 128), -1.0, dtype=torch.float32)
        canvas[:, :, 40:88, 60:66] = 1.0  # Large vertical bar (48x6 = 288 px)
        canvas[:, :, 10:12, 10:12] = 1.0  # Tiny 2x2 noise dot (4 px < MIN_AREA)

        result = postprocess(canvas)

        self.assertEqual(result.shape, (128, 128))
        self.assertEqual(result.dtype, np.uint8)
        unique_values = set(np.unique(result).tolist())
        self.assertTrue(unique_values.issubset({0, 255}))
        # Tiny noise region stays black; large bar region has white foreground pixels
        self.assertEqual(int(result[8:14, 8:14].sum()), 0)
        self.assertGreater(int(result[38:90, 58:68].sum()), 0)

    def test_segment_with_points_accumulates_includes_and_subtracts_excludes(self) -> None:
        class FakePredictor:
            device = torch.device("cpu")

            def __init__(self) -> None:
                self.reset_called = False
                self.set_image_calls = 0
                self.predict_calls = 0

            def set_image(self, image_rgb: np.ndarray) -> None:
                self.set_image_calls += 1
                self.shape = image_rgb.shape[:2]

            def predict(self, point_coords, point_labels, multimask_output=True):
                self.predict_calls += 1
                x, y = int(point_coords[0][0]), int(point_coords[0][1])
                mask = np.zeros((3, *self.shape), dtype=bool)
                # Return a 20x20 square centered on the clicked point
                y0, y1 = max(0, y - 10), min(self.shape[0], y + 10)
                x0, x1 = max(0, x - 10), min(self.shape[1], x + 10)
                mask[1, y0:y1, x0:x1] = True
                scores = np.array([0.2, 0.95, 0.5], dtype=np.float32)
                return mask, scores, None

            def reset_image(self) -> None:
                self.reset_called = True

        fake = FakePredictor()
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        # Click 1: include (25, 25); Click 2: include (75, 75); Click 3: exclude (25, 25)
        mask_two = segment_with_points(img, fake, points=[(25, 25), (75, 75)], labels=[1, 1])
        self.assertEqual(fake.set_image_calls, 1)
        self.assertEqual(fake.predict_calls, 2)
        self.assertTrue(fake.reset_called)
        # Both regions are preserved (additive union)
        self.assertEqual(int(mask_two[25, 25]), 255)
        self.assertEqual(int(mask_two[75, 75]), 255)

        mask_sub = segment_with_points(
            img, fake, points=[(25, 25), (75, 75), (25, 25)], labels=[1, 1, 0]
        )
        # First region subtracted, second region intact
        self.assertEqual(int(mask_sub[25, 25]), 0)
        self.assertEqual(int(mask_sub[75, 75]), 255)

        with self.assertRaises(ValueError):
            segment_with_points(img, fake, points=[])

    def test_zhang_suen_thinning_and_logits_postprocess(self) -> None:
        thick_line = np.zeros((64, 64), dtype=np.uint8)
        thick_line[28:35, 10:54] = 255
        thinned = zhang_suen_thinning(thick_line)
        self.assertEqual(thinned.dtype, np.uint8)
        self.assertLess(int((thinned > 0).sum()), int((thick_line > 0).sum()) // 3)
        self.assertGreater(int((thinned > 0).sum()), 30)

        logits = torch.full((1, 1, 64, 64), -6.0, dtype=torch.float32)
        logits[:, :, 28:34, 12:52] = 6.0
        out = postprocess(logits, output_mode="logits")
        self.assertTrue(set(np.unique(out).tolist()).issubset({0, 255}))
        self.assertGreater(int((out > 0).sum()), 20)


if __name__ == "__main__":
    unittest.main()
