"""Headless end-to-end orchestration for photo-to-SVG conversion."""

from __future__ import annotations

from contextlib import ExitStack
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
from PIL import Image

from silhouette_svg.config import resolve_device, settings
from silhouette_svg.models.unet import load_unet_model
from silhouette_svg.pipeline.postprocess import postprocess
from silhouette_svg.pipeline.segmentation import preprocess
from silhouette_svg.pipeline.transforms import denormalize
from silhouette_svg.pipeline.vectorize import vectorize

if TYPE_CHECKING:
    import torch.nn as nn
    from segment_anything import SamPredictor


def run_pipeline(
    image_input: str | Path | np.ndarray,
    model: nn.Module | None = None,
    predictor: SamPredictor | None = None,
    interactive: bool = True,
    save_intermediates: bool = False,
    base_name: str | None = None,
    device: str | torch.device | None = None,
    points: list[tuple[float, float]] | None = None,
    point_labels: list[int] | None = None,
    vectorize_mode: str | None = None,
) -> tuple[str, str]:
    """Execute the full photo-to-SVG vectorization pipeline.

    Shared by both the desktop GUI app (interactive=True) and the FastAPI server (interactive=False).
    """
    settings.ensure_output_dirs()
    target_device = resolve_device(device)

    if model is None:
        model = load_unet_model(device=target_device)

    if base_name is None:
        if isinstance(image_input, (str, Path)):
            base_name = Path(image_input).stem
        else:
            base_name = f"silhouette_{uuid.uuid4().hex[:8]}"

    # 1. Preprocessing (SAM segmentation + letterboxing)
    input_tensor, preprocessed_image = preprocess(
        image_input,
        predictor=predictor,
        interactive=interactive,
        device=target_device,
        points=points,
        point_labels=point_labels,
    )
    input_tensor = input_tensor.unsqueeze(0).to(target_device)

    if save_intermediates:
        preprocessing_path = settings.output_preprocessing_dir / f"{base_name}.png"
        cv2.imwrite(str(preprocessing_path), preprocessed_image)

    # 2. U-Net inference (fp16 autocast on CUDA to minimize peak VRAM)
    with ExitStack() as stack:
        stack.enter_context(torch.inference_mode())
        if target_device.type == "cuda":
            stack.enter_context(torch.autocast(device_type="cuda", dtype=torch.float16))
        prediction = model(input_tensor).float().cpu()

    if target_device.type == "cuda":
        del input_tensor
        torch.cuda.empty_cache()

    output_mode = getattr(model, "output_mode", "tanh")

    if save_intermediates:
        if output_mode == "logits":
            unet_image = (
                torch.sigmoid(prediction).squeeze().numpy().clip(0.0, 1.0) * 255.0
            ).astype("uint8")
        elif output_mode == "prob":
            unet_image = (prediction.squeeze().numpy().clip(0.0, 1.0) * 255.0).astype("uint8")
        else:
            unet_image = denormalize(prediction)
        unet_path = settings.output_unet_dir / f"{base_name}.png"
        Image.fromarray(unet_image).save(str(unet_path))

    # 3. Morphological postprocessing & thinning
    prob_threshold = float(getattr(model, "default_prob_threshold", 0.35))
    binary_image = postprocess(
        prediction,
        output_mode=output_mode,
        prob_threshold=prob_threshold,
    )

    if save_intermediates:
        postprocessing_path = settings.output_postprocessing_dir / f"{base_name}.png"
        Image.fromarray(binary_image).save(str(postprocessing_path))

    # 4. SVG vectorization (skeleton open-polylines by default for prob/logits models)
    resolved_vec_mode = vectorize_mode or (
        "skeleton" if output_mode in ("logits", "prob") else "potrace"
    )
    vectorization_path = settings.output_vectorization_dir / f"{base_name}.svg"
    svg_path = vectorize(binary_image, vectorization_path, mode=resolved_vec_mode)
    svg_content = svg_path.read_text(encoding="utf-8")

    return str(svg_path), svg_content
