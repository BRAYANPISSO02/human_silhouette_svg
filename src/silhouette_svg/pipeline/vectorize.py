"""SVG vectorization via open-polyline skeleton tracing or Potrace contour extraction."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from silhouette_svg.config import settings
from silhouette_svg.pipeline.postprocess import thin_binary

_NEIGHBORS_8 = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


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


def _chaikin_smooth(points: np.ndarray, closed: bool = False, passes: int = 1) -> np.ndarray:
    """Apply Chaikin corner-cutting smoothing to soften 1px pixel staircases."""
    pts = points.astype(np.float32)
    for _ in range(passes):
        if len(pts) < 3:
            break
        if closed:
            nxt = np.roll(pts, -1, axis=0)
            q = 0.75 * pts + 0.25 * nxt
            r = 0.25 * pts + 0.75 * nxt
            out = np.empty((len(pts) * 2, 2), dtype=np.float32)
            out[0::2] = q
            out[1::2] = r
            pts = out
        else:
            q = 0.75 * pts[:-1] + 0.25 * pts[1:]
            r = 0.25 * pts[:-1] + 0.75 * pts[1:]
            out = np.empty((2 * (len(pts) - 1) + 2, 2), dtype=np.float32)
            out[0] = pts[0]
            out[1:-1:2] = q
            out[2:-1:2] = r
            out[-1] = pts[-1]
            pts = out
    return pts


def extract_skeleton_polylines(
    skeleton: np.ndarray,
    min_points: int = 5,
) -> list[tuple[np.ndarray, bool]]:
    """Trace a 1-pixel binary skeleton into open chains and true closed loops (no double-tracing)."""
    ys, xs = np.nonzero(skeleton > 0)
    if len(xs) == 0:
        return []

    fg_set = set(zip(ys.tolist(), xs.tolist()))
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for r, c in fg_set:
        nbrs: list[tuple[int, int]] = []
        for dr, dc in _NEIGHBORS_8:
            nr, nc = r + dr, c + dc
            if (nr, nc) not in fg_set:
                continue
            # Skip redundant diagonal edge if an orthogonal 4-connected path already connects them
            if dr != 0 and dc != 0 and ((r + dr, c) in fg_set or (r, c + dc) in fg_set):
                continue
            nbrs.append((nr, nc))
        adj[(r, c)] = nbrs

    def _edge_key(u: tuple[int, int], v: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
        return (u, v) if u < v else (v, u)

    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    polylines: list[tuple[np.ndarray, bool]] = []

    # 1. Start from all non-degree-2 nodes (endpoints and junctions) to trace open branches
    special_nodes = [node for node, nbrs in adj.items() if len(nbrs) != 2]
    for start in special_nodes:
        for nxt in adj[start]:
            ek = _edge_key(start, nxt)
            if ek in visited_edges:
                continue

            chain = [start, nxt]
            visited_edges.add(ek)
            prev, curr = start, nxt

            while len(adj[curr]) == 2:
                n0, n1 = adj[curr]
                cand = n1 if n0 == prev else n0
                ek_next = _edge_key(curr, cand)
                if ek_next in visited_edges:
                    break
                visited_edges.add(ek_next)
                chain.append(cand)
                prev, curr = curr, cand

            is_junction_bridge = len(adj[start]) >= 3 and len(adj[curr]) >= 3
            if len(chain) >= min_points or (is_junction_bridge and len(chain) >= 2):
                is_closed = chain[0] == chain[-1] and len(chain) >= 4
                pts_xy = np.array([[c, r] for r, c in chain], dtype=np.float32)
                polylines.append((pts_xy, is_closed))

    # 2. Trace remaining pure degree-2 closed loops
    for node, nbrs in adj.items():
        if len(nbrs) != 2:
            continue
        for nxt in nbrs:
            ek = _edge_key(node, nxt)
            if ek in visited_edges:
                continue

            chain = [node, nxt]
            visited_edges.add(ek)
            prev, curr = node, nxt

            while True:
                n0, n1 = adj[curr]
                cand = n1 if n0 == prev else n0
                ek_next = _edge_key(curr, cand)
                if ek_next in visited_edges:
                    break
                visited_edges.add(ek_next)
                chain.append(cand)
                prev, curr = curr, cand
                if curr == node:
                    break

            if len(chain) >= min_points:
                pts_xy = np.array([[c, r] for r, c in chain[:-1]], dtype=np.float32)
                polylines.append((pts_xy, True))

    return polylines


def polyline_to_svg_path(points_xy: np.ndarray, closed: bool = False) -> str:
    """Serialize an open or closed polyline into an SVG path string."""
    if len(points_xy) < 2:
        return ""
    x0, y0 = points_xy[0]
    commands = [f"M {x0:.1f} {y0:.1f}"]
    for x, y in points_xy[1:]:
        commands.append(f"L {x:.1f} {y:.1f}")
    if closed:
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
            '<g fill="none" stroke="black" stroke-width="1.2" '
            'stroke-linecap="round" stroke-linejoin="round">'
        ),
    ]
    for path in paths:
        if path:
            svg_lines.append(f'<path d="{path}"/>')
    svg_lines.extend(["</g>", "</svg>"])

    target.write_text("\n".join(svg_lines), encoding="utf-8")
    return target


def vectorize_skeleton(
    binary_image: np.ndarray,
    output_path: str | Path,
    min_points: int = 5,
    simplify_epsilon: float = 1.2,
    smooth_passes: int = 1,
) -> Path:
    """Vectorize a binary stroke map into single-pass open polylines (no hollow double-contours)."""
    skeleton = thin_binary(binary_image)
    height, width = skeleton.shape[:2]
    chains = extract_skeleton_polylines(skeleton, min_points=min_points)

    paths: list[str] = []
    for pts_xy, is_closed in chains:
        smoothed = _chaikin_smooth(pts_xy, closed=is_closed, passes=smooth_passes)
        contour_fmt = smoothed.reshape((-1, 1, 2)).astype(np.float32)
        simplified = cv2.approxPolyDP(contour_fmt, simplify_epsilon, is_closed).reshape((-1, 2))
        if len(simplified) >= 2:
            paths.append(polyline_to_svg_path(simplified, closed=is_closed))

    return save_svg(paths, width, height, output_path)


def vectorize(
    binary_image: np.ndarray,
    output_path: str | Path,
    potrace_path: str | Path | None = None,
    min_area: float = 8.0,
    epsilon_factor: float = 0.0015,
    *,
    mode: str = "potrace",
) -> Path:
    """Vectorize a binary stroke map using either open-polyline skeleton tracing or Potrace."""
    if mode == "skeleton":
        return vectorize_skeleton(binary_image, output_path)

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
