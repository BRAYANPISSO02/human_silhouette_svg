"""Tests for FastAPI endpoints using dependency injection without loading model weights."""

from __future__ import annotations

import importlib.util
import unittest

import cv2
import numpy as np

HAS_API_TEST_DEPS = (
    importlib.util.find_spec("fastapi") is not None
    and importlib.util.find_spec("httpx") is not None
)


@unittest.skipUnless(HAS_API_TEST_DEPS, "fastapi and httpx are required for API tests")
class TestApiEndpoints(unittest.TestCase):
    def test_health_and_vectorize_endpoints(self) -> None:
        from fastapi.testclient import TestClient

        from silhouette_svg.apps.api import create_app

        def fake_pipeline(*args, **kwargs):
            return "/tmp/mock_silhouette.svg", '<svg xmlns="http://www.w3.org/2000/svg"></svg>'

        app = create_app(load_models=False, pipeline_fn=fake_pipeline)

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

            good_resp = client.post(
                "/api/vectorize",
                files={"file": ("person.png", encoded.tobytes(), "image/png")},
            )
            self.assertEqual(good_resp.status_code, 200)
            payload = good_resp.json()
            self.assertEqual(payload["status"], "success")
            self.assertEqual(payload["filename"], "mock_silhouette.svg")
            self.assertIn("<svg", payload["svg"])


if __name__ == "__main__":
    unittest.main()
