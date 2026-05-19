"""
Mirror Reflection Module for 3D Human Body Scans
==================================================

Creates left-right (or front-back, top-bottom) mirror reflections
of 3D point clouds from PLY files. Supports multiple reflection
axes and centering strategies.

Use case: Generate a mirror reflection of a standing human scan
to enable symmetry analysis via ICP alignment.

Dependencies: numpy, open3d
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np


@dataclass
class MirrorResult:
    """Result of a mirror reflection operation."""

    # Transformed points
    mirrored_vertices: np.ndarray  # (N, 3)

    # Transformation matrix applied
    transformation_matrix: np.ndarray  # (4, 4)

    # Reflection details
    reflection_axis: str
    center_point: np.ndarray  # (3,) center used for reflection

    # Optional: original points (for comparison)
    original_vertices: Optional[np.ndarray] = None

    def __str__(self) -> str:
        return (
            f"MirrorResult(axis={self.reflection_axis}, center={self.center_point}, "
            f"n_points={len(self.mirrored_vertices)})"
        )


# ---------------------------------------------------------------------------
# Core mirroring
# ---------------------------------------------------------------------------

def mirror_scan(
    vertices: np.ndarray,
    axis: str = "y",
    center: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Mirror a point cloud across the given axis.

    For a standing human scan (Z = up):
    - axis='y' → left-right mirror (most common for body scans)
    - axis='z' → front-back mirror
    - axis='x' → left-right (alternative coordinate convention)

    Reflection is performed through the centroid (default) or a
    user-specified center point.

    Args:
        vertices: Vertex array of shape (N, 3).
        axis: Reflection axis ('x', 'y', or 'z').
        center: Reflection center point. Defaults to centroid.

    Returns:
        Mirrored vertex array, shape (N, 3).

    Raises:
        ValueError: on invalid axis or vertex shape.
    """
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"vertices must be (N, 3), got shape {vertices.shape}")

    axis = axis.lower()
    if axis not in ("x", "y", "z"):
        raise ValueError(f"axis must be 'x', 'y', or 'z', got '{axis}'")

    idx = {"x": 0, "y": 1, "z": 2}[axis]

    if center is None:
        center = np.mean(vertices, axis=0)
    else:
        center = np.asarray(center, dtype=np.float64)

    mirrored = vertices.copy().astype(np.float64)
    mirrored[:, idx] = 2 * center[idx] - mirrored[:, idx]
    return mirrored


def mirror_with_matrix(
    vertices: np.ndarray,
    axis: str = "y",
    center: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Mirror and return both the transformed points AND the 4×4 matrix.

    Args:
        vertices: Vertex array of shape (N, 3).
        axis: Reflection axis.
        center: Reflection center. Defaults to centroid.

    Returns:
        Tuple of (mirrored_vertices, transformation_matrix).
    """
    mirrored = mirror_scan(vertices, axis=axis, center=center)

    idx = {"x": 0, "y": 1, "z": 2}[axis.lower()]
    if center is None:
        center = np.mean(vertices, axis=0)

    # Build 4×4 mirror matrix
    T = np.eye(4, dtype=np.float64)
    T[idx, idx] = -1
    T[3, idx] = 2 * center[idx]

    return mirrored, T


# ---------------------------------------------------------------------------
# High-level API
# ---------------------------------------------------------------------------

def create_mirror(
    vertices: np.ndarray,
    axis: str = "y",
    center: Optional[np.ndarray] = None,
) -> MirrorResult:
    """Create a mirror reflection with full metadata.

    This is the primary entry point for mirroring a body scan.

    Args:
        vertices: Original vertex array (N, 3).
        axis: Reflection axis ('y' for left-right, 'z' for front-back).
        center: Custom center for reflection. Defaults to centroid.

    Returns:
        MirrorResult with mirrored vertices, transformation matrix,
        and metadata.
    """
    mirrored, T = mirror_with_matrix(vertices, axis=axis, center=center)

    return MirrorResult(
        mirrored_vertices=mirrored,
        transformation_matrix=T,
        reflection_axis=axis,
        center_point=center if center is not None else np.mean(vertices, axis=0),
        original_vertices=vertices.copy(),
    )


# ---------------------------------------------------------------------------
# Body-aware mirroring (auto-detect reflection plane)
# ---------------------------------------------------------------------------

def auto_mirror_body(
    vertices: np.ndarray,
    upright_axis: str = "z",
) -> MirrorResult:
    """Automatically detect the best mirror axis for a body scan.

    Strategy:
    1. Align the body so upright_axis is vertical
    2. Compute bounding box extents
    3. Use the horizontal axis that produces the most
       symmetric reflection (minimises ICP error)

    Since we don't have a target yet, we use the heuristic:
    the wider axis (left-right) is the natural mirror axis
    for a standing human.

    Args:
        vertices: Vertex array (N, 3).
        upright_axis: The axis that points up ('x', 'y', or 'z').

    Returns:
        MirrorResult with the auto-detected reflection.
    """
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"vertices must be (N, 3), got {vertices.shape}")

    upright_idx = {"x": 0, "y": 1, "z": 2}[upright_axis.lower()]

    # Get bounding box
    bbox_min = vertices.min(axis=0)
    bbox_max = vertices.max(axis=0)
    extents = bbox_max - bbox_min

    # The mirror axis should be one of the horizontal axes
    horizontal_axes = [i for i in range(3) if i != upright_idx]

    # Heuristic: use the axis with the smallest extent as mirror axis
    # (body is narrower left-right than front-back typically)
    mirror_axis_idx = min(horizontal_axes, key=lambda i: extents[i])
    mirror_axis = {0: "x", 1: "y", 2: "z"}[mirror_axis_idx]

    return create_mirror(vertices, axis=mirror_axis)


# ---------------------------------------------------------------------------
# Symmetry metrics
# ---------------------------------------------------------------------------

def compute_symmetry_error(
    original: np.ndarray,
    mirrored: np.ndarray,
    threshold: float = 0.02,
) -> dict:
    """Compute symmetry error metrics between original and mirrored scans.

    Args:
        original: Original vertices (N, 3).
        mirrored: Mirrored vertices (N, 3), same order.
        threshold: Correspondence distance threshold.

    Returns:
        Dictionary with:
        - mean_distance: mean closest-point distance
        - median_distance: median closest-point distance
        - max_distance: maximum closest-point distance
        - percentile_90: 90th percentile distance
        - percentile_95: 95th percentile distance
        - symmetric_points: fraction of points within threshold
    """
    import open3d as o3d

    src = o3d.geometry.PointCloud()
    src.points = o3d.utility.Vector3dVector(original.astype(np.float64))

    tgt = o3d.geometry.PointCloud()
    tgt.points = o3d.utility.Vector3dVector(mirrored.astype(np.float64))

    # Find correspondences
    _, dists, _ = src.search_hybrid_vector_3d(tgt, threshold * 5, 1)
    dists = np.asarray(dists).flatten()
    dists = dists[dists < threshold * 5]  # filter out outliers

    if len(dists) == 0:
        return {
            "mean_distance": float("inf"),
            "median_distance": float("inf"),
            "max_distance": float("inf"),
            "percentile_90": float("inf"),
            "percentile_95": float("inf"),
            "symmetric_points": 0.0,
        }

    return {
        "mean_distance": float(np.mean(dists)),
        "median_distance": float(np.median(dists)),
        "max_distance": float(np.max(dists)),
        "percentile_90": float(np.percentile(dists, 90)),
        "percentile_95": float(np.percentile(dists, 95)),
        "symmetric_points": float(np.sum(dists < threshold) / len(dists)),
    }
