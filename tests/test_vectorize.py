"""Tests for contour simplification, SVG serialization, and Potrace vectorization."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from silhouette_svg.config import settings
from silhouette_svg.pipeline.vectorize import (
    contour_to_svg_path,
    filter_contours,
    find_contours,
    save_svg,
    simplify_contours,
    vectorize,
    vectorize_skeleton,
)


class TestVectorize(unittest.TestCase):
    def test_contour_pipeline_and_save_svg(self) -> None:
        binary = np.zeros((128, 128), dtype=np.uint8)
        cv2.rectangle(binary, (24, 24), (104, 104), 255, thickness=3)

        contours = find_contours(binary)
        filtered = filter_contours(contours, min_area=8.0)
        simplified = simplify_contours(filtered)
        paths = [p for c in simplified if (p := contour_to_svg_path(c))]

        self.assertGreater(len(paths), 0)
        self.assertTrue(paths[0].startswith("M "))
        self.assertTrue(paths[0].endswith("Z"))

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_svg = Path(tmp_dir) / "shape.svg"
            saved = save_svg(paths, width=128, height=128, output_path=out_svg)
            content = saved.read_text(encoding="utf-8")

            self.assertIn("<svg ", content)
            self.assertIn('viewBox="0 0 128 128"', content)
            self.assertIn("<path d=", content)

    @unittest.skipUnless(settings.potrace_path.exists(), "Potrace executable not installed")
    def test_vectorize_creates_svg_without_leaving_temp_files(self) -> None:
        binary = np.zeros((128, 128), dtype=np.uint8)
        cv2.circle(binary, (64, 64), 36, 255, thickness=3)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            out_svg = tmp / "circle.svg"
            result_path = vectorize(binary, out_svg)

            self.assertTrue(result_path.exists())
            content = result_path.read_text(encoding="utf-8")
            self.assertIn("<svg ", content)
            self.assertIn("<path ", content)
            # Only the target SVG should exist inside the output directory
            self.assertEqual([p.name for p in tmp.iterdir()], ["circle.svg"])

    def test_vectorize_skeleton_emits_open_polylines_without_closing_z(self) -> None:
        binary = np.zeros((128, 128), dtype=np.uint8)
        cv2.line(binary, (16, 64), (112, 64), 255, thickness=3)

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_svg = Path(tmp_dir) / "open_line.svg"
            result_path = vectorize_skeleton(binary, out_svg)
            content = result_path.read_text(encoding="utf-8")

            self.assertIn("<svg ", content)
            self.assertIn("<path d=\"M ", content)
            self.assertNotIn(" Z\"", content)


if __name__ == "__main__":
    unittest.main()
