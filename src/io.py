"""
PLY I/O and Point Cloud Transformation Module
==============================================

Provides core PLY file reading/writing (via open3d), point cloud
normalization, mirroring, and subsampling utilities for 3D human
body scans.

Supports both ASCII and binary PLY formats (little-endian and
big-endian).  open3d handles format detection automatically.

Functions
---------
load_ply(path)          -> np.ndarray [N, 3]
save_ply(path, vertices, colors=None)
mirror_scan(vertices, axis='z') -> np.ndarray [N, 3]
normalize_scan(vertices, upright_axis='y') -> np.ndarray [N, 3]
subsample_points(vertices, n=10000) -> np.ndarray [M, 3]
"""

from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import open3d as o3d


# ---------------------------------------------------------------------------
# PLY I/O  (open3d-based, supports ASCII + binary)
# ---------------------------------------------------------------------------


def load_ply(path: Union[str, Path], with_color: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, Optional[np.ndarray]]]:
    """Load a PLY file (ASCII or binary) and return vertex coordinates.

    Args:
        path: Path to the .ply file.
        with_color: If True, also return vertex colours (N, 3) in 0-1 range,
                    or None if the file has no colour property.

    Returns:
        If *with_color* is False:
            np.ndarray of shape (N, 3), dtype float64.
        If *with_color* is True:
            Tuple of (vertices, colors) where *colors* has shape (N, 3)
            or is None.

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if the file has zero vertices or cannot be parsed.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"PLY file not found: {path}")

    pcd = o3d.io.read_point_cloud(str(path))

    if pcd.has_points() is False or len(pcd.points) == 0:
        raise ValueError(f"PLY file has no vertices: {path}")

    vertices = np.asarray(pcd.points, dtype=np.float64)  # (N, 3)

    if not with_color:
        return vertices

    if pcd.has_colors():
        colors = np.asarray(pcd.colors, dtype=np.float64)  # (N, 3), 0-1
    else:
        colors = None

    return vertices, colors


def save_ply(
    path: Union[str, Path],
    vertices: np.ndarray,
    colors: Optional[np.ndarray] = None,
):
    """Save vertex coordinates (and optional colours) to a binary PLY file.

    Args:
        path:     Destination file path (.ply).
        vertices: np.ndarray of shape (N, 3).
        colors:   Optional np.ndarray of shape (N, 3) with RGB values in
                  0-255 (uint8) or 0-1 (float).  Values outside 0-1 will be
                  clipped.

    Returns:
        Absolute path to the saved file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"vertices must be (N, 3), got shape {vertices.shape}")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(vertices)

    if colors is not None:
        if colors.dtype == np.uint8:
            colors = colors.astype(np.float64) / 255.0
        colors = np.clip(colors, 0.0, 1.0)
        pcd.colors = o3d.utility.Vector3dVector(colors)

    o3d.io.write_point_cloud(str(path), pcd, write_ascii=False)
    return str(path.resolve())


# ---------------------------------------------------------------------------
# Mirroring
# ---------------------------------------------------------------------------


def mirror_scan(
    vertices: np.ndarray,
    axis: str = "z",
    center: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Mirror a point cloud across the given axis plane.

    Reflection is performed through the centre point (default: the centroid
    of the cloud).  For a human body scan standing on the Z axis and facing
    forward, mirroring along *axis='x'* swaps left/right; *axis='z'* flips
    front/back.

    Args:
        vertices: np.ndarray of shape (N, 3).
        axis:     Axis to mirror ('x', 'y', or 'z').
        center:   Reflection centre. Defaults to the centroid of *vertices*.

    Returns:
        Mirrored copy of *vertices*, shape (N, 3).

    Raises:
        ValueError: on invalid axis.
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

    mirrored = vertices.copy()
    mirrored[:, idx] = 2 * center[idx] - vertices[:, idx]
    return mirrored


# ---------------------------------------------------------------------------
# Normalisation  (center + scale + orient)
# ---------------------------------------------------------------------------


def normalize_scan(
    vertices: np.ndarray,
    upright_axis: str = "y",
) -> np.ndarray:
    """Centre, scale, and orient a point cloud.

    Steps:
        1. **Center** the cloud at the origin by subtracting the mean.
        2. **Scale** so the bounding-box diagonal equals 1.
        3. **Orient** so the longest axis of the bounding box aligns with
           the *upright_axis* (default 'y').

    Args:
        vertices:     np.ndarray of shape (N, 3).
        upright_axis: Axis that should point "up" after orientation
                      ('x', 'y', or 'z').

    Returns:
        Transformed vertex array, shape (N, 3).
    """
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"vertices must be (N, 3), got shape {vertices.shape}")

    v = vertices.astype(np.float64).copy()

    # 1. Center at origin
    centroid = np.mean(v, axis=0)
    v -= centroid

    # 2. Scale to unit bounding-box diagonal
    diag = np.max(v, axis=0) - np.min(v, axis=0)
    scale = np.linalg.norm(diag)
    if scale > 0:
        v /= scale

    # 3. Orient: align longest axis with upright_axis
    upright_idx = {"x": 0, "y": 1, "z": 2}[upright_axis.lower()]
    longest_axis = np.argmax(diag)  # diag still holds pre-scale values

    if longest_axis != upright_idx:
        # Build rotation: swap longest axis with upright axis
        rot = np.eye(3, dtype=np.float64)
        rot[[longest_axis, upright_idx]] = rot[[upright_idx, longest_axis]]
        v = v @ rot.T

    return v


# ---------------------------------------------------------------------------
# Subsampling
# ---------------------------------------------------------------------------


def subsample_points(
    vertices: np.ndarray,
    n: int = 10000,
    method: str = "uniform",
    random_state: Optional[int] = None,
) -> np.ndarray:
    """Subsample a point cloud to approximately *n* points.

    Args:
        vertices:     np.ndarray of shape (N, 3).
        n:            Target number of points.
        method:       Sampling strategy.
            - ``'uniform'``  : random sampling (default).
            - ``'fps'``      : farthest-point sampling via open3d (slower,
                              better coverage).
            - ``'voxel'``    : voxel-based downsampling; pass *n* as a hint
                              for the voxel size estimation.
        random_state: Seed for reproducible uniform sampling.

    Returns:
        np.ndarray of shape (M, 3) where M <= n (or original size if
        N < n).
    """
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"vertices must be (N, 3), got shape {vertices.shape}")

    N = len(vertices)
    if N <= n:
        return vertices.copy()

    if method == "uniform":
        rng = np.random.default_rng(random_state)
        idx = rng.choice(N, size=n, replace=False)
        idx.sort()
        return vertices[idx].copy()

    elif method == "fps":
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(vertices)
        pcd = pcd.farthest_point_down_sample(num_sample=n)
        return np.asarray(pcd.points, dtype=np.float64)

    elif method == "voxel":
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(vertices)
        # Estimate voxel size: volume of unit cube / n points
        bbox = o3d.geometry.OrientedBoundingBox.create_from_points(
            o3d.utility.Vector3dVector(vertices)
        )
        vol = bbox.volume
        if vol > 0:
            voxel_size = max((vol / n) ** (1.0 / 3.0), 1e-6)
        else:
            voxel_size = 1e-3
        pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
        return np.asarray(pcd.points, dtype=np.float64)

    else:
        raise ValueError(f"Unknown method '{method}'; choose 'uniform', 'fps', or 'voxel'")
