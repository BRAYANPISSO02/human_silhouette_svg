"""Tests for shared image/tensor normalization and denormalization transforms."""

from __future__ import annotations

import unittest

import numpy as np
import torch
from PIL import Image

from silhouette_svg.pipeline.transforms import denormalize, input_transform, output_transform


class TestTransforms(unittest.TestCase):
    def test_input_transform_handles_rgba_and_normalizes_to_minus_one_one(self) -> None:
        img_rgba = Image.new("RGBA", (32, 32), color=(255, 128, 0, 200))
        tensor = input_transform(img_rgba)

        self.assertEqual(tuple(tensor.shape), (3, 32, 32))
        self.assertAlmostEqual(float(tensor[0].mean()), 1.0, places=4)
        self.assertAlmostEqual(float(tensor[2].mean()), -1.0, places=4)

    def test_output_transform_returns_single_channel_normalized(self) -> None:
        img = Image.new("RGB", (32, 32), color=(255, 255, 255))
        tensor = output_transform(img)

        self.assertEqual(tuple(tensor.shape), (1, 32, 32))
        self.assertAlmostEqual(float(tensor.mean()), 1.0, places=4)

    def test_denormalize_handles_3d_4d_and_clamping(self) -> None:
        tensor_3d = torch.tensor([[[-1.5, 0.0, 1.5]]], dtype=torch.float32)
        tensor_4d = tensor_3d.unsqueeze(0)

        out_3d = denormalize(tensor_3d)
        out_4d = denormalize(tensor_4d)

        self.assertEqual(out_3d.dtype, np.uint8)
        self.assertEqual(out_3d.shape, (1, 3))
        np.testing.assert_array_equal(out_3d, np.array([[0, 127, 255]], dtype=np.uint8))
        np.testing.assert_array_equal(out_3d, out_4d)


if __name__ == "__main__":
    unittest.main()
