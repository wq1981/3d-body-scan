"""
ICP Alignment Module for 3D Human Body Scan Registration
=========================================================

Implements Iterative Closest Point (ICP) algorithms to align
an original body scan with its mirrored reflection. Supports
multiple ICP variants:

- Point-to-Point ICP (Besl & McKay, 1992)
- Point-to-Plane ICP (Chen & Medioni, 1992)
- RANSAC-based Global Registration with FPFH descriptors
- Symmetric ICP (iterative mirror + refine)

Primary use case: register original scan to its own mirror reflection
to detect and quantify body asymmetry.

Dependencies: numpy, open3d
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Data classes for ICP results
# ---------------------------------------------------------------------------

@dataclass
class ICPResult:
    """Result of an ICP alignment run."""

    # Transformation matrix: applies to *source* to align it to *target*
    transformation: np.ndarray  # (4, 4)

    # Metrics
    fitness: float              # inlier overlap ratio (higher = better)
    inlier_rmse: float          # RMSE of inlier correspondences (lower = better)
    inlier_count: int           # number of inlier correspondences
    total_source: int           # source point count
    total_target: int           # target point count

    # Iteration history
    iteration_history: list = field(default_factory=list)
    elapsed_seconds: float = 0.0

    def __str__(self) -> str:
        return (
            f"ICPResult(fitness={self.fitness:.4f}, inlier_rmse={self.inlier_rmse:.6f}, "
            f"inliers={self.inlier_count}/{self.total_source}, "
            f"elapsed={self.elapsed_seconds:.2f}s)"
        )


@dataclass
class RegistrationConfig:
    """Configuration for ICP registration."""

    # Correspondence distance threshold (units of the point cloud scale)
    # For body scans normalized to ~1.0, 0.01–0.05 is typical
    threshold: float = 0.02

    # Maximum iterations
    max_iterations: int = 300

    # Convergence criteria
    convergence_tolerance: float = 1e-6
    convergence_step_size: float = 1e-8

    # Point-to-plane requires point normals
    use_point_to_plane: bool = True

    # RANSAC parameters (for global registration)
    ransac_n: int = 4
    ransac_checks: int = 100
    ransac_max_correspondence_distance: float = 0.02

    # FPFH descriptor parameters (for global registration)
    fpfh_radius: float = 0.05
    fpfh_max_nn: int = 50

    # Whether to record iteration history
    record_history: bool = True


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _estimate_normals(pcd, param=None):
    """Estimate point normals if not present."""
    if pcd.has_normals():
        return
    if param is None:
        param = o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
    pcd.estimate_normals(search_param=param)


def _compute_fpfh(pcd, radius=0.05, max_nn=50):
    """Compute FPFH features for a point cloud."""
    import open3d as o3d
    _estimate_normals(pcd)
    return o3d.pipelines.registration.compute_fpfh_feature(
        pcd,
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn),
    )


# ---------------------------------------------------------------------------
# 1. Point-to-Point ICP
# ---------------------------------------------------------------------------

def register_p2p(
    source: np.ndarray,
    target: np.ndarray,
    init_transform: Optional[np.ndarray] = None,
    config: Optional[RegistrationConfig] = None,
) -> ICPResult:
    """Point-to-point ICP (Besl & McKay, 1992).

    Minimises E(T) = Σ ||p − Tq||² over correspondence set K = {(p, q)}.

    Args:
        source: Source point cloud, shape (N, 3).
        target: Target point cloud, shape (M, 3).
        init_transform: Initial 4×4 guess. Defaults to identity.
        config: Optional config overrides.

    Returns:
        ICPResult with transformation and metrics.
    """
    import open3d as o3d

    if config is None:
        config = RegistrationConfig()

    if init_transform is None:
        init_transform = np.eye(4)

    src = o3d.geometry.PointCloud()
    src.points = o3d.utility.Vector3dVector(source.astype(np.float64))

    tgt = o3d.geometry.PointCloud()
    tgt.points = o3d.utility.Vector3dVector(target.astype(np.float64))

    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
        max_iteration=config.max_iterations,
        relative_transformation=config.convergence_tolerance,
        min_step_size=config.convergence_step_size,
    )

    est = o3d.pipelines.registration.TransformationEstimationPointToPoint()

    t0 = time.time()
    reg = o3d.pipelines.registration.registration_icp(
        src, tgt, config.threshold, init_transform,
        est, criteria,
    )
    elapsed = time.time() - t0

    history = _extract_history(src, tgt, reg, config)

    return ICPResult(
        transformation=np.asarray(reg.transformation, dtype=np.float64),
        fitness=reg.fitness,
        inlier_rmse=reg.inlier_rmse,
        inlier_count=len(reg.correspondence_set),
        total_source=len(source),
        total_target=len(target),
        iteration_history=history,
        elapsed_seconds=elapsed,
    )


# ---------------------------------------------------------------------------
# 2. Point-to-Plane ICP
# ---------------------------------------------------------------------------

def register_p2pl(
    source: np.ndarray,
    target: np.ndarray,
    init_transform: Optional[np.ndarray] = None,
    config: Optional[RegistrationConfig] = None,
) -> ICPResult:
    """Point-to-plane ICP (Chen & Medioni, 1992).

    Uses surface normals for faster convergence when an initial
    alignment is available.

    Args:
        source: Source point cloud, shape (N, 3).
        target: Target point cloud, shape (M, 3).
        init_transform: Initial 4×4 guess. Defaults to identity.
        config: Optional config overrides.

    Returns:
        ICPResult with transformation and metrics.
    """
    import open3d as o3d

    if config is None:
        config = RegistrationConfig()

    if init_transform is None:
        init_transform = np.eye(4)

    src = o3d.geometry.PointCloud()
    src.points = o3d.utility.Vector3dVector(source.astype(np.float64))

    tgt = o3d.geometry.PointCloud()
    tgt.points = o3d.utility.Vector3dVector(target.astype(np.float64))

    # Estimate normals for point-to-plane
    tgt.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
    )
    # Also estimate for source (helps convergence)
    src.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
    )

    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
        max_iteration=config.max_iterations,
        relative_transformation=config.convergence_tolerance,
        min_step_size=config.convergence_step_size,
    )

    est = o3d.pipelines.registration.TransformationEstimationPointToPlane()

    t0 = time.time()
    reg = o3d.pipelines.registration.registration_icp(
        src, tgt, config.threshold, init_transform,
        est, criteria,
    )
    elapsed = time.time() - t0

    history = _extract_history(src, tgt, reg, config)

    return ICPResult(
        transformation=np.asarray(reg.transformation, dtype=np.float64),
        fitness=reg.fitness,
        inlier_rmse=reg.inlier_rmse,
        inlier_count=len(reg.correspondence_set),
        total_source=len(source),
        total_target=len(target),
        iteration_history=history,
        elapsed_seconds=elapsed,
    )


# ---------------------------------------------------------------------------
# 3. RANSAC Global Registration with FPFH
# ---------------------------------------------------------------------------

def register_global_ransac(
    source: np.ndarray,
    target: np.ndarray,
    config: Optional[RegistrationConfig] = None,
) -> Tuple[ICPResult, dict]:
    """Global registration using RANSAC + FPFH descriptors.

    Useful when the initial alignment is poor (e.g. when the mirror
    reflection hasn't been roughly centered yet).

    This is a two-step process:
    1. Compute FPFH features on both clouds
    2. Run RANSAC to find the best inlier set
    3. Refine with point-to-point ICP

    Args:
        source: Source point cloud, shape (N, 3).
        target: Target point cloud, shape (M, 3).
        config: Optional config overrides.

    Returns:
        Tuple of (ICPResult, info_dict) where info_dict contains
        FPFH descriptor sizes and RANSAC stats.
    """
    import open3d as o3d

    if config is None:
        config = RegistrationConfig()

    # Downsample for efficiency (RANSAC on full cloud is slow)
    src_ds = o3d.geometry.PointCloud()
    src_ds.points = o3d.utility.Vector3dVector(source.astype(np.float64))
    src_ds = src_ds.voxel_down_sample(voxel_size=config.threshold * 2)

    tgt_ds = o3d.geometry.PointCloud()
    tgt_ds.points = o3d.utility.Vector3dVector(target.astype(np.float64))
    tgt_ds = tgt_ds.voxel_down_sample(voxel_size=config.threshold * 2)

    info = {
        "source_downsampled": len(src_ds.points),
        "target_downsampled": len(tgt_ds.points),
        "ransac_n": config.ransac_n,
    }

    # Compute FPFH
    src_fpfh = _compute_fpfh(
        src_ds, radius=config.fpfh_radius, max_nn=config.fpfh_max_nn
    )
    tgt_fpfh = _compute_fpfh(
        tgt_ds, radius=config.fpfh_radius, max_nn=config.fpfh_max_nn
    )
    info["fpfh_source_size"] = len(src_fpfh.data.T)
    info["fpfh_target_size"] = len(tgt_fpfh.data.T)

    # RANSAC
    result = o3d.pipelines.registration.registration_ransac_based_on_fpfh_feature(
        src_ds, tgt_ds, src_fpfh, tgt_fpfh,
        max_correspondence_distance=config.ransac_max_correspondence_distance,
        transformation_estimation=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=config.ransac_n,
        checks=config.ransac_checks,
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(
            config.ransac_checks, config.ransac_n
        ),
    )

    info["ransac_inliers"] = len(result.correspondence_set)

    # Refine with ICP on full-resolution clouds
    refined = register_p2p(
        source, target,
        init_transform=np.asarray(result.transformation, dtype=np.float64),
        config=config,
    )

    return refined, info


# ---------------------------------------------------------------------------
# 4. Symmetric ICP (iterative mirror + refine)
# ---------------------------------------------------------------------------

def symmetric_icp(
    source: np.ndarray,
    steps: int = 5,
    config: Optional[RegistrationConfig] = None,
) -> Tuple[ICPResult, list]:
    """Symmetric ICP — iteratively mirror and refine.

    Algorithm:
    1. Mirror source
    2. ICP-align mirrored → source
    3. Re-mirror the result
    4. Repeat

    Converges to a symmetric average of the two views.
    Useful for body symmetry analysis.

    Args:
        source: Source point cloud, shape (N, 3).
        steps: Number of mirror-refine iterations.
        config: Optional config overrides.

    Returns:
        Tuple of (final ICPResult, list of per-step results).
    """
    import open3d as o3d

    if config is None:
        config = RegistrationConfig()

    current = source.copy()
    per_step = []

    for i in range(steps):
        # Mirror current along Y axis (left-right swap)
        centroid = np.mean(current, axis=0)
        mirrored = current.copy()
        mirrored[:, 1] = 2 * centroid[1] - mirrored[:, 1]

        # ICP: align mirrored → source
        result = register_p2p(mirrored, source, config=config)

        current = (result.transformation @ np.column_stack([mirrored, np.ones(len(mirrored))]).T).T[:, :3]
        result.iteration_history = [f"step_{i+1}"]
        per_step.append(result)

    return per_step[-1], per_step


# ---------------------------------------------------------------------------
# 5. Multi-resolution ICP (coarse → fine)
# ---------------------------------------------------------------------------

def register_multiresolution(
    source: np.ndarray,
    target: np.ndarray,
    levels: int = 3,
    config: Optional[RegistrationConfig] = None,
) -> ICPResult:
    """Multi-resolution ICP: coarse alignment then refinement.

    1. Downsample source and target
    2. Run ICP at low resolution
    3. Up-sample and refine at each level

    More robust to local minima than single-resolution ICP.

    Args:
        source: Source point cloud, shape (N, 3).
        target: Target point cloud, shape (M, 3).
        levels: Number of resolution levels.
        config: Optional config overrides.

    Returns:
        ICPResult from the finest resolution.
    """
    import open3d as o3d

    if config is None:
        config = RegistrationConfig()

    # Build pyramid
    src_pyramid = _build_pyramid(source, levels)
    tgt_pyramid = _build_pyramid(target, levels)

    # Start from coarsest level
    init = np.eye(4)

    for level in range(len(src_pyramid) - 1, -1, -1):
        src_level = src_pyramid[level]
        tgt_level = tgt_pyramid[level]

        # Adjust threshold for this resolution level
        level_config = RegistrationConfig(
            threshold=config.threshold * (2 ** level),
            max_iterations=config.max_iterations // (levels - level),
        )

        result = register_p2p(src_level, tgt_level, init_transform=init, config=level_config)
        init = result.transformation

    # Final refinement at full resolution
    final = register_p2p(source, target, init_transform=init, config=config)
    return final


# ---------------------------------------------------------------------------
# Evaluation utilities
# ---------------------------------------------------------------------------

def evaluate_registration(
    source: np.ndarray,
    target: np.ndarray,
    transformation: np.ndarray,
    threshold: float = 0.02,
) -> dict:
    """Evaluate a given transformation between two point clouds.

    Args:
        source: Source points (N, 3).
        target: Target points (M, 3).
        transformation: 4×4 transformation matrix.
        threshold: Correspondence distance threshold.

    Returns:
        Dictionary with 'fitness', 'inlier_rmse', 'inlier_count', 'total'.
    """
    import open3d as o3d

    src = o3d.geometry.PointCloud()
    src.points = o3d.utility.Vector3dVector(source.astype(np.float64))
    tgt = o3d.geometry.PointCloud()
    tgt.points = o3d.utility.Vector3dVector(target.astype(np.float64))

    # Apply transformation to source
    src.transform(transformation)

    result = o3d.pipelines.registration.evaluate_registration(src, tgt, threshold)
    return {
        "fitness": result.fitness,
        "inlier_rmse": result.inlier_rmse,
        "inlier_count": len(result.correspondence_set),
        "total_source": len(source),
        "total_target": len(target),
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _extract_history(src, tgt, reg, config):
    """Extract iteration history from Open3D registration result."""
    if not config.record_history:
        return []

    history = []
    if hasattr(reg, 'registration_meta'):
        meta = reg.registration_meta
        if isinstance(meta, dict):
            for entry in meta.get('history', []):
                if isinstance(entry, dict) and 'RMSE' in entry:
                    history.append({
                        'iteration': entry.get('iteration', 0),
                        'rmse': entry.get('RMSE', 0),
                    })
    return history


def _build_pyramid(points: np.ndarray, levels: int) -> list:
    """Build a resolution pyramid by successive voxel downsampling."""
    import open3d as o3d

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))

    # Estimate voxel size: start with a large voxel, halve each level
    bbox = pcd.get_axis_aligned_boundingbox()
    diag = bbox.get_max_bound() - bbox.get_min_bound()
    max_dim = max(diag)
    if max_dim == 0:
        return [points.copy()]

    # Coarsest level: voxel size = diag / 8
    coarsest_voxel = max_dim / 8.0

    pyramid = []
    voxel = coarsest_voxel
    for _ in range(levels):
        down = pcd.voxel_down_sample(voxel_size=voxel)
        points_level = np.asarray(down.points, dtype=np.float64)
        pyramid.append(points_level)
        voxel *= 0.5

    return pyramid
