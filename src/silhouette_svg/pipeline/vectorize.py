"""Potrace smoothing, contour simplification, and SVG export."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from silhouette_svg.config import settings


def find_contours(binary_image: np.ndarray) -> list[np.ndarray]:
    """Find all contours in a binary image (white strokes on black background)."""
    contours, _ = cv2.findContours(binary_image, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return list(contours)


def filter_contours(contours: list[np.ndarray], min_area: float = 8.0) -> list[np.ndarray]:
    """Discard tiny contours whose area is below min_area."""
    return [c for c in contours if cv2.contourArea(c) >= min_area]


def simplify_contours(
    contours: list[np.ndarray],
    epsilon_factor: float = 0.0015,
) -> list[np.ndarray]:
    """Simplify contours via Douglas-Peucker approximation scaled to each contour perimeter."""
    simplified: list[np.ndarray] = []
    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        epsilon = epsilon_factor * perimeter
        simplified.append(cv2.approxPolyDP(contour, epsilon, True))
    return simplified


def contour_to_svg_path(contour: np.ndarray) -> str:
    """Convert an OpenCV contour array into a closed SVG path string (M, L, Z)."""
    if len(contour) < 2:
        return ""
    first_x, first_y = contour[0][0]
    commands = [f"M {first_x} {first_y}"]
    for point in contour[1:]:
        x, y = point[0]
        commands.append(f"L {x} {y}")
    commands.append("Z")
    return " ".join(commands)


def save_svg(paths: list[str], width: int, height: int, output_path: str | Path) -> Path:
    """Serialize SVG path commands to disk."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    svg_lines = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        ),
        (
            '<g fill="none" stroke="black" stroke-width="1" '
            'stroke-linecap="round" stroke-linejoin="round">'
        ),
    ]
    for path in paths:
        if path:
            svg_lines.append(f'<path d="{path}"/>')
    svg_lines.extend(["</g>", "</svg>"])

    target.write_text("\n".join(svg_lines), encoding="utf-8")
    return target


def vectorize(
    binary_image: np.ndarray,
    output_path: str | Path,
    potrace_path: str | Path | None = None,
    min_area: float = 8.0,
    epsilon_factor: float = 0.0015,
) -> Path:
    """Run Potrace raster smoothing inside an isolated temp directory and export SVG paths."""
    binary = Path(potrace_path) if potrace_path else settings.potrace_path
    if not binary.exists():
        raise FileNotFoundError(f"Potrace executable not found at: {binary}")

    potrace_input = 255 - binary_image

    with tempfile.TemporaryDirectory(prefix="silhouette_potrace_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        temp_bmp = tmp_path / "input.bmp"
        temp_pgm = tmp_path / "smoothed.pgm"

        cv2.imwrite(str(temp_bmp), potrace_input)
        subprocess.run(
            [str(binary), "--pgm", str(temp_bmp), "-o", str(temp_pgm)],
            check=True,
        )

        smoothed = cv2.imread(str(temp_pgm), cv2.IMREAD_GRAYSCALE)
        if smoothed is None:
            raise RuntimeError(f"Potrace did not produce a readable PGM file at: {temp_pgm}")

    _, smoothed_binary = cv2.threshold(smoothed, 127, 255, cv2.THRESH_BINARY_INV)
    height, width = smoothed_binary.shape

    contours = find_contours(smoothed_binary)
    contours = filter_contours(contours, min_area=min_area)
    contours = simplify_contours(contours, epsilon_factor=epsilon_factor)

    paths = [path for contour in contours if (path := contour_to_svg_path(contour))]
    return save_svg(paths, width, height, output_path)
