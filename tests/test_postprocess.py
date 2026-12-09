"""Tests for postprocessing morphology and aspect-ratio-preserving letterboxing."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from silhouette_svg.pipeline.postprocess import postprocess
from silhouette_svg.pipeline.segmentation import resize_image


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


if __name__ == "__main__":
    unittest.main()
