"""FastAPI application serving the vectorization endpoint and static frontend."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.responses import Response

from silhouette_svg import __version__
from silhouette_svg.config import resolve_device, settings
from silhouette_svg.models.unet import load_unet_model
from silhouette_svg.pipeline.runner import run_pipeline
from silhouette_svg.pipeline.segmentation import load_sam, segment_with_points

PipelineFn = Callable[..., tuple[str, str]]
SegmentFn = Callable[..., np.ndarray]


def _parse_points_payload(
    raw_points: str | None,
) -> tuple[list[tuple[float, float]] | None, list[int] | None]:
    """Parse optional JSON points payload: [{"x": float, "y": float, "label": 0|1}, ...]."""
    if not raw_points:
        return None, None

    try:
        parsed = json.loads(raw_points)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON in points field.") from exc

    if not isinstance(parsed, list):
        raise HTTPException(status_code=400, detail="points must be a JSON list.")
    if len(parsed) == 0:
        return None, None

    coords: list[tuple[float, float]] = []
    labels: list[int] = []
    for item in parsed:
        if not isinstance(item, dict) or "x" not in item or "y" not in item:
            raise HTTPException(
                status_code=400,
                detail="Each point must be an object with numeric 'x' and 'y' fields.",
            )
        try:
            x_val = float(item["x"])
            y_val = float(item["y"])
            label_val = int(item.get("label", 1))
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="Point coordinates/labels must be numeric.") from exc

        if label_val not in (0, 1):
            raise HTTPException(status_code=400, detail="Point label must be 0 or 1.")

        coords.append((x_val, y_val))
        labels.append(label_val)

    return coords, labels


def _mask_to_overlay_base64(mask: np.ndarray) -> str:
    """Encode a binary mask (0/255) into a translucent blue RGBA PNG data URL payload."""
    h, w = mask.shape[:2]
    overlay = np.zeros((h, w, 4), dtype=np.uint8)
    fg = mask > 0
    # BGRA for OpenCV: translucent brand blue fill
    overlay[fg] = (220, 144, 52, 115)

    # Crisp outline around selected region
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (220, 144, 52, 235), thickness=2)

    ok, encoded = cv2.imencode(".png", overlay)
    if not ok:
        raise RuntimeError("Failed to encode mask overlay PNG.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


class NoCacheStaticFiles(StaticFiles):
    """Serve frontend static assets with no-store headers to avoid stale cached JS/HTML."""

    async def get_response(self, path: str, scope: Any) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        return response


def create_app(
    *,
    load_models: bool = True,
    pipeline_fn: PipelineFn = run_pipeline,
    segment_fn: SegmentFn = segment_with_points,
    frontend_dir: Path | None = None,
) -> FastAPI:
    """Create a configured FastAPI application using lifespan-managed model loading."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        device = resolve_device()
        application.state.device = device
        application.state.pipeline_fn = pipeline_fn
        application.state.segment_fn = segment_fn
        application.state.inference_lock = asyncio.Lock()

        if load_models:
            print(f"[INFO] Initializing server on device: {device}")
            application.state.model = load_unet_model(device=device)
            print("[INFO] U-Net model loaded successfully.")
            application.state.predictor = load_sam(device=device)
            print("[INFO] SAM model loaded successfully.")
        else:
            application.state.model = None
            application.state.predictor = None

        yield

    application = FastAPI(
        title="Human Silhouette SVG API",
        description="Convert photos of people into clean SVG vector silhouettes.",
        version=__version__,
        lifespan=lifespan,
    )

    @application.get("/health")
    async def health(request: Request) -> JSONResponse:
        models_ready = (
            getattr(request.app.state, "model", None) is not None
            and getattr(request.app.state, "predictor", None) is not None
        )
        device = getattr(request.app.state, "device", None)
        return JSONResponse(
            {
                "status": "ok",
                "version": __version__,
                "device": str(device) if device is not None else "uninitialized",
                "models_loaded": models_ready,
            }
        )

    @application.post("/api/segment-preview")
    async def segment_preview(
        request: Request,
        file: UploadFile = File(...),
        points: str = Form(...),
    ) -> JSONResponse:
        if not file.content_type or not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Uploaded file must be a valid image.")

        coords, labels = _parse_points_payload(points)
        if not coords:
            raise HTTPException(status_code=400, detail="At least one point is required for preview.")

        contents = await file.read()
        np_buffer = np.frombuffer(contents, np.uint8)
        image_bgr = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise HTTPException(status_code=400, detail="Could not decode uploaded image.")

        try:
            segmenter: SegmentFn = request.app.state.segment_fn
            lock: asyncio.Lock = request.app.state.inference_lock
            async with lock:
                mask = await run_in_threadpool(
                    segmenter,
                    image_bgr,
                    getattr(request.app.state, "predictor", None),
                    points=coords,
                    labels=labels,
                )
            overlay_b64 = _mask_to_overlay_base64(mask)
            return JSONResponse(
                {
                    "status": "success",
                    "mask_png_base64": overlay_b64,
                }
            )
        except Exception as exc:
            print(f"[ERROR] Failed to preview segmentation: {exc}")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @application.post("/api/vectorize")
    async def vectorize_image(
        request: Request,
        file: UploadFile = File(...),
        points: str | None = Form(default=None),
    ) -> JSONResponse:
        if not file.content_type or not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Uploaded file must be a valid image.")

        coords, labels = _parse_points_payload(points)

        contents = await file.read()
        np_buffer = np.frombuffer(contents, np.uint8)
        image_bgr = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)

        if image_bgr is None:
            raise HTTPException(status_code=400, detail="Could not decode uploaded image.")

        try:
            executor: PipelineFn = request.app.state.pipeline_fn
            lock: asyncio.Lock = request.app.state.inference_lock
            kwargs: dict[str, Any] = {
                "model": getattr(request.app.state, "model", None),
                "predictor": getattr(request.app.state, "predictor", None),
                "interactive": False,
                "device": getattr(request.app.state, "device", None),
            }
            if coords:
                kwargs["points"] = coords
                kwargs["point_labels"] = labels

            async with lock:
                svg_path, svg_content = await run_in_threadpool(
                    executor,
                    image_bgr,
                    **kwargs,
                )
            return JSONResponse(
                {
                    "status": "success",
                    "filename": Path(svg_path).name,
                    "svg": svg_content,
                }
            )
        except Exception as exc:
            print(f"[ERROR] Failed to process image: {exc}")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    static_dir = frontend_dir or settings.frontend_dir
    if static_dir.exists():
        application.mount(
            "/",
            NoCacheStaticFiles(directory=str(static_dir), html=True),
            name="frontend",
        )

    return application


app: Any = create_app()


def run_server() -> None:
    """Console entry point to launch the FastAPI server with Uvicorn."""
    import uvicorn

    uvicorn.run(
        "silhouette_svg.apps.api:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
    )


if __name__ == "__main__":
    run_server()
