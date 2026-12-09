"""FastAPI application serving the vectorization endpoint and static frontend."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from silhouette_svg import __version__
from silhouette_svg.config import resolve_device, settings
from silhouette_svg.models.unet import load_unet_model
from silhouette_svg.pipeline.runner import run_pipeline
from silhouette_svg.pipeline.segmentation import load_sam

PipelineFn = Callable[..., tuple[str, str]]


def create_app(
    *,
    load_models: bool = True,
    pipeline_fn: PipelineFn = run_pipeline,
    frontend_dir: Path | None = None,
) -> FastAPI:
    """Create a configured FastAPI application using lifespan-managed model loading."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        device = resolve_device()
        application.state.device = device
        application.state.pipeline_fn = pipeline_fn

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

    @application.post("/api/vectorize")
    async def vectorize_image(request: Request, file: UploadFile = File(...)) -> JSONResponse:
        if not file.content_type or not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Uploaded file must be a valid image.")

        contents = await file.read()
        np_buffer = np.frombuffer(contents, np.uint8)
        image_bgr = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)

        if image_bgr is None:
            raise HTTPException(status_code=400, detail="Could not decode uploaded image.")

        try:
            executor: PipelineFn = request.app.state.pipeline_fn
            svg_path, svg_content = executor(
                image_bgr,
                model=getattr(request.app.state, "model", None),
                predictor=getattr(request.app.state, "predictor", None),
                interactive=False,
                device=getattr(request.app.state, "device", None),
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
            StaticFiles(directory=str(static_dir), html=True),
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
