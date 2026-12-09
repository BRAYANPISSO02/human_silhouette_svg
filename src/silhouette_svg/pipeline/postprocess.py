"""Postprocessing from continuous U-Net output to a clean binary stroke map."""

from __future__ import annotations

import cv2
import numpy as np
import torch

from silhouette_svg.pipeline.transforms import denormalize

ADAPTIVE_BLOCK_SIZE = 31
ADAPTIVE_C = -5
MIN_AREA = 25
MORPH_KERNEL_SIZE = (3, 3)


def postprocess(
    prediction: torch.Tensor,
    block_size: int = ADAPTIVE_BLOCK_SIZE,
    adaptive_c: int = ADAPTIVE_C,
    min_area: int = MIN_AREA,
    morph_kernel_size: tuple[int, int] = MORPH_KERNEL_SIZE,
) -> np.ndarray:
    """Convert a U-Net prediction tensor in [-1, 1] into a cleaned binary stroke image."""
    gray = denormalize(prediction)

    # Automatic contrast stretching using p1..p99 percentiles
    p1 = float(np.percentile(gray, 1))
    p99 = float(np.percentile(gray, 99))
    stretched = (gray.astype(np.float32) - p1) / (p99 - p1 + 1e-8)
    gray = (np.clip(stretched, 0.0, 1.0) * 255.0).astype(np.uint8)

    # Gaussian adaptive thresholding
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        adaptive_c,
    )

    # Connected-component noise filtering
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    clean = np.zeros_like(binary)
    for label_id in range(1, num_labels):
        if stats[label_id, cv2.CC_STAT_AREA] >= min_area:
            clean[labels == label_id] = 255

    # Connect fragmented strokes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, morph_kernel_size)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)

    # Ensure dark background and white foreground strokes
    if float(np.mean(clean)) > 127.0:
        clean = 255 - clean

    # Optional skeletonization when opencv-contrib ximgproc is installed
    if hasattr(cv2, "ximgproc"):
        clean = cv2.ximgproc.thinning(clean)

    return clean
