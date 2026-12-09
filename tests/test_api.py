"""Tests for FastAPI endpoints using dependency injection without loading model weights."""

from __future__ import annotations

import importlib.util
import json
import unittest

import cv2
import numpy as np

HAS_API_TEST_DEPS = (
    importlib.util.find_spec("fastapi") is not None
    and importlib.util.find_spec("httpx") is not None
)


@unittest.skipUnless(HAS_API_TEST_DEPS, "fastapi and httpx are required for API tests")
class TestApiEndpoints(unittest.TestCase):
    def test_health_segment_preview_and_vectorize_endpoints(self) -> None:
        from fastapi.testclient import TestClient

        from silhouette_svg.apps.api import create_app

        captured: dict[str, object] = {}

        def fake_pipeline(*args, **kwargs):
            captured["vectorize_kwargs"] = kwargs
            return "/tmp/mock_silhouette.svg", '<svg xmlns="http://www.w3.org/2000/svg"></svg>'

        def fake_segment(image_bgr, predictor, *, points, labels):
            captured["preview_points"] = points
            captured["preview_labels"] = labels
            mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
            mask[4:28, 4:28] = 255
            return mask

        app = create_app(
            load_models=False,
            pipeline_fn=fake_pipeline,
            segment_fn=fake_segment,
        )

        with TestClient(app) as client:
            health_resp = client.get("/health")
            self.assertEqual(health_resp.status_code, 200)
            self.assertEqual(health_resp.json()["status"], "ok")

            bad_resp = client.post(
                "/api/vectorize",
                files={"file": ("notes.txt", b"not an image", "text/plain")},
            )
            self.assertEqual(bad_resp.status_code, 400)

            dummy = np.zeros((32, 32, 3), dtype=np.uint8)
            ok, encoded = cv2.imencode(".png", dummy)
            self.assertTrue(ok)
            png_bytes = encoded.tobytes()

            # Automatic mode (no points)
            auto_resp = client.post(
                "/api/vectorize",
                files={"file": ("person.png", png_bytes, "image/png")},
            )
            self.assertEqual(auto_resp.status_code, 200)
            self.assertNotIn("points", captured["vectorize_kwargs"])

            # Interactive mode (explicit include + exclude points)
            pts_json = json.dumps([{"x": 16, "y": 12, "label": 1}, {"x": 2, "y": 2, "label": 0}])
            preview_resp = client.post(
                "/api/segment-preview",
                files={"file": ("person.png", png_bytes, "image/png")},
                data={"points": pts_json},
            )
            self.assertEqual(preview_resp.status_code, 200)
            self.assertIn("mask_png_base64", preview_resp.json())
            self.assertEqual(captured["preview_points"], [(16.0, 12.0), (2.0, 2.0)])
            self.assertEqual(captured["preview_labels"], [1, 0])

            manual_resp = client.post(
                "/api/vectorize",
                files={"file": ("person.png", png_bytes, "image/png")},
                data={"points": pts_json},
            )
            self.assertEqual(manual_resp.status_code, 200)
            self.assertEqual(captured["vectorize_kwargs"]["points"], [(16.0, 12.0), (2.0, 2.0)])
            self.assertEqual(captured["vectorize_kwargs"]["point_labels"], [1, 0])

            # Invalid points payload returns 400
            invalid_pts_resp = client.post(
                "/api/vectorize",
                files={"file": ("person.png", png_bytes, "image/png")},
                data={"points": "not-json"},
            )
            self.assertEqual(invalid_pts_resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
