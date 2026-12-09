"""Postprocessing from model output (tanh or logits) to a clean 1-pixel binary stroke map."""

from __future__ import annotations

import cv2
import numpy as np
import torch

from silhouette_svg.pipeline.transforms import denormalize

ADAPTIVE_BLOCK_SIZE = 31
ADAPTIVE_C = -5
MIN_AREA = 25
MORPH_KERNEL_SIZE = (3, 3)


def zhang_suen_thinning(binary_image: np.ndarray, max_iterations: int = 100) -> np.ndarray:
    """Vectorized pure-NumPy Zhang-Suen skeletonization (works without opencv-contrib ximgproc)."""
    img = (binary_image > 0).astype(np.uint8)
    if img.sum() == 0:
        return np.zeros_like(binary_image, dtype=np.uint8)

    # Pad 1px border to avoid boundary wraparound
    padded = np.pad(img, 1, mode="constant", constant_values=0)

    for _ in range(max_iterations):
        changed = False
        for step in (0, 1):
            p2 = padded[:-2, 1:-1]
            p3 = padded[:-2, 2:]
            p4 = padded[1:-1, 2:]
            p5 = padded[2:, 2:]
            p6 = padded[2:, 1:-1]
            p7 = padded[2:, :-2]
            p8 = padded[1:-1, :-2]
            p9 = padded[:-2, :-2]
            center = padded[1:-1, 1:-1]

            neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )

            cond_common = (center == 1) & (neighbors >= 2) & (neighbors <= 6) & (transitions == 1)
            if step == 0:
                cond_step = ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                cond_step = ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)

            to_remove = cond_common & cond_step
            if np.any(to_remove):
                padded[1:-1, 1:-1][to_remove] = 0
                changed = True

        if not changed:
            break

    return (padded[1:-1, 1:-1] * 255).astype(np.uint8)


def thin_binary(binary_image: np.ndarray) -> np.ndarray:
    """Thin a binary stroke image to 1-pixel width using cv2.ximgproc or Zhang-Suen fallback."""
    if hasattr(cv2, "ximgproc"):
        return cv2.ximgproc.thinning(binary_image)
    return zhang_suen_thinning(binary_image)


def _filter_small_components(binary: np.ndarray, min_area: int) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    clean = np.zeros_like(binary)
    for label_id in range(1, num_labels):
        if stats[label_id, cv2.CC_STAT_AREA] >= min_area:
            clean[labels == label_id] = 255
    return clean


def postprocess(
    prediction: torch.Tensor,
    block_size: int = ADAPTIVE_BLOCK_SIZE,
    adaptive_c: int = ADAPTIVE_C,
    min_area: int = MIN_AREA,
    morph_kernel_size: tuple[int, int] = MORPH_KERNEL_SIZE,
    *,
    output_mode: str = "tanh",
    prob_threshold: float = 0.35,
) -> np.ndarray:
    """Convert a model output tensor into a cleaned 1-pixel binary stroke image.

    - output_mode='logits': applies sigmoid and direct probability thresholding (no noise amplification).
    - output_mode='tanh': legacy percentile contrast stretch + Gaussian adaptive threshold.
    """
    if output_mode in ("logits", "prob"):
        if output_mode == "logits":
            probs = torch.sigmoid(prediction.float()).squeeze().detach().cpu().numpy()
        else:
            probs = prediction.float().squeeze().detach().cpu().numpy()
        prob_u8 = (np.clip(probs, 0.0, 1.0) * 255.0).astype(np.uint8)
        # Light blur suppresses flat-plateau micro-noise inside solid hair regions before ridge extraction.
        smoothed = cv2.GaussianBlur(prob_u8, (3, 3), 0)
        local_ridges = cv2.adaptiveThreshold(
            smoothed,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            15,
            -8,
        )
        gate_thresh = int(round(prob_threshold * 255.0))
        gated = cv2.bitwise_and(local_ridges, (prob_u8 >= gate_thresh).astype(np.uint8) * 255)
        clean = _filter_small_components(gated, min_area=min(min_area, 10))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, morph_kernel_size)
        clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)
        return thin_binary(clean)

    # Legacy tanh path
    gray = denormalize(prediction)

    p1 = float(np.percentile(gray, 1))
    p99 = float(np.percentile(gray, 99))
    stretched = (gray.astype(np.float32) - p1) / (p99 - p1 + 1e-8)
    gray = (np.clip(stretched, 0.0, 1.0) * 255.0).astype(np.uint8)

    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        adaptive_c,
    )

    clean = _filter_small_components(binary, min_area=min_area)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, morph_kernel_size)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)

    if float(np.mean(clean)) > 127.0:
        clean = 255 - clean

    return thin_binary(clean)
