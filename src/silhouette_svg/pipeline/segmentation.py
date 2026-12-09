"""Foreground person segmentation with SAM and aspect-ratio-preserving letterboxing."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image

from silhouette_svg.config import resolve_device, settings
from silhouette_svg.pipeline.transforms import input_transform

if TYPE_CHECKING:
    import torch
    from segment_anything import SamPredictor

TARGET_SIZE = 512


def load_image(image_path: str | Path) -> np.ndarray:
    """Load an image from disk as a BGR NumPy array."""
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
    return image_bgr


def load_sam(
    checkpoint_path: str | Path | None = None,
    device: str | torch.device | None = None,
    model_type: str = "vit_h",
) -> SamPredictor:
    """Load Segment Anything (SAM) onto the target device and return a SamPredictor."""
    from segment_anything import SamPredictor, sam_model_registry

    weights_path = Path(checkpoint_path) if checkpoint_path else settings.sam_checkpoint
    if not weights_path.exists():
        raise FileNotFoundError(f"Could not find SAM checkpoint at: {weights_path}")

    target_device = resolve_device(device)
    sam = sam_model_registry[model_type](checkpoint=str(weights_path))
    sam.to(device=target_device)
    sam.eval()
    return SamPredictor(sam)


def clean_mask(mask: np.ndarray, kernel_size: int = 7) -> np.ndarray:
    """Apply morphological closing followed by opening to remove small holes and speckles."""
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)


def combine_masks(masks_stack: list[np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    """Combine a stack of binary masks with bitwise OR and apply morphological cleanup."""
    combined = np.zeros(shape, dtype=np.uint8)
    for mask in masks_stack:
        combined = cv2.bitwise_or(combined, mask)
    return clean_mask(combined, kernel_size=7)


def apply_mask(image_bgr: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Mask out the background of a BGR image using a binary mask (255=foreground, 0=background)."""
    if mask is None:
        raise ValueError("Segmentation was cancelled.")
    return cv2.bitwise_and(image_bgr, image_bgr, mask=mask)


def resize_image(image_bgr: np.ndarray, target_size: int = TARGET_SIZE) -> np.ndarray:
    """Resize an image preserving aspect ratio and center-pad it onto a square black canvas."""
    height, width = image_bgr.shape[:2]
    scale = min(target_size / width, target_size / height)
    new_width = int(width * scale)
    new_height = int(height * scale)

    resized = cv2.resize(image_bgr, (new_width, new_height), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)

    x_offset = (target_size - new_width) // 2
    y_offset = (target_size - new_height) // 2
    canvas[y_offset : y_offset + new_height, x_offset : x_offset + new_width] = resized
    return canvas


def segment_person_interactive(
    image_bgr: np.ndarray,
    predictor: SamPredictor,
    display_size: int = 800,
) -> np.ndarray | None:
    """Interactive OpenCV segmentation loop (Left-click: add mask, Z: undo, S: confirm, ESC: cancel)."""
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    predictor.set_image(image_rgb)

    masks_stack: list[np.ndarray] = []
    shape = image_bgr.shape[:2]
    mask_total = np.zeros(shape, dtype=np.uint8)

    def rebuild() -> None:
        nonlocal mask_total
        mask_total = combine_masks(masks_stack, shape)

    def on_click(event: int, x: int, y: int, flags: int, param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        input_point = np.array([[x, y]])
        input_label = np.array([1])
        masks, scores, _ = predictor.predict(
            point_coords=input_point,
            point_labels=input_label,
            multimask_output=True,
        )
        best_mask = masks[int(np.argmax(scores))].astype(np.uint8) * 255
        masks_stack.append(clean_mask(best_mask, kernel_size=5))
        rebuild()
        cv2.imshow("Mask", mask_total)

    h, w = shape
    scale = min(display_size / w, display_size / h, 1.0)
    display_width = int(w * scale)
    display_height = int(h * scale)

    cv2.namedWindow("Image", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Mask", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Image", display_width, display_height)
    cv2.resizeWindow("Mask", display_width, display_height)
    cv2.imshow("Image", image_bgr)
    cv2.imshow("Mask", mask_total)
    cv2.setMouseCallback("Image", on_click)

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord("z"):
            if masks_stack:
                masks_stack.pop()
                rebuild()
                cv2.imshow("Mask", mask_total)
        elif key == ord("s"):
            cv2.destroyAllWindows()
            return mask_total
        elif key == 27:
            cv2.destroyAllWindows()
            return None


def segment_person_automatic(image_bgr: np.ndarray, predictor: SamPredictor) -> np.ndarray:
    """Headless segmentation using SAM point prompts along the vertical center axis."""
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    predictor.set_image(image_rgb)

    h, w = image_bgr.shape[:2]
    input_points = np.array(
        [
            [w // 2, h // 2],
            [w // 2, h // 3],
            [w // 2, 2 * (h // 3)],
        ]
    )
    input_labels = np.array([1, 1, 1])

    masks, scores, _ = predictor.predict(
        point_coords=input_points,
        point_labels=input_labels,
        multimask_output=True,
    )

    best_mask = masks[int(np.argmax(scores))].astype(np.uint8) * 255
    return clean_mask(best_mask, kernel_size=7)


def preprocess(
    image_input: str | Path | np.ndarray,
    predictor: SamPredictor | None = None,
    interactive: bool = True,
    device: str | torch.device | None = None,
) -> tuple[torch.Tensor, np.ndarray]:
    """Segment, mask, letterbox, and convert an input image to a [3, 512, 512] tensor."""
    if predictor is None:
        predictor = load_sam(device=device)

    if isinstance(image_input, (str, Path)):
        image_bgr = load_image(image_input)
    elif isinstance(image_input, np.ndarray):
        image_bgr = image_input
    else:
        raise TypeError(f"Unsupported image_input type: {type(image_input)}")

    if interactive:
        mask = segment_person_interactive(image_bgr, predictor)
    else:
        mask = segment_person_automatic(image_bgr, predictor)

    segmented = apply_mask(image_bgr, mask)
    resized = resize_image(segmented)
    image_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = input_transform(Image.fromarray(image_rgb))
    return tensor, resized
