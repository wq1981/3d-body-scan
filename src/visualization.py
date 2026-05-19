"""
3D Visualization Module for Body Scan Analysis
================================================

Provides interactive 3D visualization of point clouds using Open3D,
including:
- Original and mirrored scan display
- Segmented body parts with color coding
- ICP alignment overlay (before/after)
- Side-by-side comparison view
- PLY I/O utilities (load_ply, export_segmented_ply, mirror_point_cloud)
- BodyPartVisualizer class for main.py compatibility

Dependencies: numpy, open3d

Exports used by main.py:
    map_28_to_8, BODY_PART_COLORS_8, SIMPLIFIED_PART_NAMES_8, LABEL_TO_NAME_8,
    load_ply, export_segmented_ply, mirror_point_cloud,
    BodyPartVisualizer, visualize_scan, visualize_aligned
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants — 28-class → 8-class mapping (for main.py compatibility)
# ---------------------------------------------------------------------------

# HumanPartSegmentation 28 classes:
#   0=rest, 1=head, 2=neck, 3=r_shoulder, 4=l_shoulder,
#   5=r_upper_arm, 6=l_upper_arm, 7=r_elbow, 8=l_elbow,
#   9=r_forearm, 10=l_forearm, 11=r_wrist, 12=l_wrist,
#   13=r_hand, 14=l_hand, 15=main_body,
#   16=r_hip, 17=l_hip, 18=r_thigh, 19=l_thigh,
#   20=r_knee, 21=l_knee, 22=r_leg, 23=l_leg,
#   24=r_ankle, 25=l_ankle, 26=r_foot, 27=l_foot

SIMPLIFIED_PART_NAMES_8 = [
    "head", "shoulders", "upper_arm", "forearm",
    "thigh", "shin", "pelvis", "chest",
]

LABEL_TO_NAME_8 = {i: name for i, name in enumerate(SIMPLIFIED_PART_NAMES_8)}

BODY_PART_COLORS_8 = {
    0: np.array([255,   0,   0], dtype=np.float64) / 255.0,      # head — red
    1: np.array([255, 140,   0], dtype=np.float64) / 255.0,      # shoulders — orange
    2: np.array([ 50, 205,  50], dtype=np.float64) / 255.0,      # upper_arm — lime green
    3: np.array([ 65, 105, 225], dtype=np.float64) / 255.0,      # forearm — royal blue
    4: np.array([255, 215,   0], dtype=np.float64) / 255.0,      # thigh — gold
    5: np.array([153,  50, 204], dtype=np.float64) / 255.0,      # shin — orchid purple
    6: np.array([  0, 206, 209], dtype=np.float64) / 255.0,      # pelvis — dark turquoise
    7: np.array([255, 105, 180], dtype=np.float64) / 255.0,      # chest — hot pink
}

# Map 28-class index → 8-class label (matching segmentation.py CLASS_MAP_28_TO_8)
_MAP_28_TO_8 = np.full(28, 7, dtype=np.int64)  # default: chest (7)
_MAP_28_TO_8[1]     = 0   # head
_MAP_28_TO_8[2]     = 1   # neck → shoulders
_MAP_28_TO_8[3]     = 1   # r_shoulder → shoulders
_MAP_28_TO_8[4]     = 1   # l_shoulder → shoulders
_MAP_28_TO_8[5]     = 2   # r_upper_arm → upper_arm
_MAP_28_TO_8[6]     = 2   # l_upper_arm → upper_arm
_MAP_28_TO_8[7]     = 3   # r_elbow → forearm
_MAP_28_TO_8[8]     = 3   # l_elbow → forearm
_MAP_28_TO_8[9]     = 3   # r_forearm → forearm
_MAP_28_TO_8[10]    = 3   # l_forearm → forearm
_MAP_28_TO_8[16]    = 6   # r_hip → pelvis
_MAP_28_TO_8[17]    = 6   # l_hip → pelvis
_MAP_28_TO_8[18]    = 4   # r_thigh → thigh
_MAP_28_TO_8[19]    = 4   # l_thigh → thigh
_MAP_28_TO_8[20]    = 4   # r_knee → thigh
_MAP_28_TO_8[21]    = 4   # l_knee → thigh
_MAP_28_TO_8[22]    = 5   # r_leg → shin
_MAP_28_TO_8[23]    = 5   # l_leg → shin
_MAP_28_TO_8[24]    = 5   # r_ankle → shin
_MAP_28_TO_8[25]    = 5   # l_ankle → shin


def map_28_to_8(labels_28: np.ndarray) -> np.ndarray:
    """Map 28-class labels to 8 simplified categories.

    Args:
        labels_28: Array of shape (N,) with values 0-27.

    Returns:
        Array of shape (N,) with values 0-7.
    """
    return _MAP_28_TO_8[labels_28]


def get_legend() -> str:
    """Return a text legend for the 8 body part colors."""
    lines = ["=== Body Part Color Legend ==="]
    for i, name in enumerate(SIMPLIFIED_PART_NAMES_8):
        rgb = BODY_PART_COLORS_8[i]
        hex_color = f"#{int(rgb[0]*255):02x}{int(rgb[1]*255):02x}{int(rgb[2]*255):02x}"
        lines.append(f"  [{i:2d}] {name:12s} {hex_color}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# PLY I/O utilities (for main.py compatibility)
# ---------------------------------------------------------------------------

def load_ply(path: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Load a PLY file and return vertices (and optional colors).

    Args:
        path: Path to the .ply file.

    Returns:
        Tuple of (vertices, colors) where vertices is (N, 3) float64
        and colors is (N, 3) float64 in [0,1] or None.
    """
    import open3d as o3d
    pcd = o3d.io.read_point_cloud(path)
    vertices = np.asarray(pcd.points, dtype=np.float64)
    colors = None
    if pcd.has_colors():
        colors = np.asarray(pcd.colors, dtype=np.float64)
    return vertices, colors


def mirror_point_cloud(vertices: np.ndarray, axis: str = "x") -> np.ndarray:
    """Mirror a point cloud across the given axis.

    Args:
        vertices: Vertex array (N, 3).
        axis: Axis to mirror ('x', 'y', or 'z').

    Returns:
        Mirrored vertex array (N, 3).
    """
    idx = {"x": 0, "y": 1, "z": 2}[axis.lower()]
    center = np.mean(vertices, axis=0)
    mirrored = vertices.copy()
    mirrored[:, idx] = 2 * center[idx] - vertices[:, idx]
    return mirrored


def export_segmented_ply(
    vertices: np.ndarray,
    labels: np.ndarray,
    output_path: str,
    num_classes: int = 8,
) -> str:
    """Export a point cloud with per-vertex colors based on segmentation labels.

    Args:
        vertices: Vertex array (N, 3).
        labels: Per-vertex labels (N,), values 0 to num_classes-1.
        output_path: Destination .ply file path.
        num_classes: Number of body part categories.

    Returns:
        Absolute path to the saved file.
    """
    import open3d as o3d

    colors = np.zeros((len(vertices), 3), dtype=np.float64)
    for lbl in range(num_classes):
        mask = labels == lbl
        if np.any(mask):
            rgb = BODY_PART_COLORS_8.get(lbl, np.array([0.5, 0.5, 0.5]))
            colors[mask] = rgb

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(vertices)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    o3d.io.write_point_cloud(output_path, pcd, write_ascii=False)
    return os.path.abspath(output_path)


# ---------------------------------------------------------------------------
# BodyPartVisualizer — main.py compatible class
# ---------------------------------------------------------------------------

class BodyPartVisualizer:
    """Interactive 3D visualizer for body scan segmentation and alignment.

    Compatible with the API expected by main.py.
    """

    def __init__(self, num_classes: int = 8):
        self.num_classes = num_classes

    @staticmethod
    def get_legend() -> str:
        return get_legend()

    def show_segmented(
        self,
        vertices: np.ndarray,
        labels: np.ndarray,
        point_size: float = 2.0,
        title: str = "Segmented Body Scan",
    ):
        """Open interactive viewer for a segmented scan."""
        import open3d as o3d

        colors = np.zeros((len(vertices), 3), dtype=np.float64)
        for lbl in range(self.num_classes):
            mask = labels == lbl
            if np.any(mask):
                rgb = BODY_PART_COLORS_8.get(lbl, np.array([0.5, 0.5, 0.5]))
                colors[mask] = rgb

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(vertices)
        pcd.colors = o3d.utility.Vector3dVector(colors)

        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name=title, width=1280, height=720)
        vis.add_geometry(pcd)

        opt = vis.get_render_option()
        opt.point_size = point_size
        opt.background_color = np.array([0.05, 0.05, 0.05])

        center = np.mean(vertices, axis=0)
        extent = max(np.ptp(vertices, axis=0))
        if extent == 0:
            extent = 1.0
        cam_params = vis.get_view_control().convert_to_camera_parameters()
        cam_params.extrinsic = _look_at_matrix(center, extent)
        vis.get_view_control().convert_from_camera_parameters(cam_params)

        return vis

    def show_aligned(
        self,
        original: np.ndarray,
        mirrored: np.ndarray,
        transform: np.ndarray,
        labels: Optional[np.ndarray] = None,
        point_size: float = 2.0,
    ):
        """Open interactive viewer for alignment comparison."""
        import open3d as o3d

        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name="Alignment Comparison", width=1400, height=720)

        # Original scan (colored by label if available)
        if labels is not None:
            colors_orig = np.zeros((len(original), 3), dtype=np.float64)
            for lbl in range(self.num_classes):
                mask = labels == lbl
                if np.any(mask):
                    rgb = BODY_PART_COLORS_8.get(lbl, np.array([0.5, 0.5, 0.5]))
                    colors_orig[mask] = rgb
        else:
            colors_orig = np.full((len(original), 3), 0.7, dtype=np.float64)

        pcd_orig = o3d.geometry.PointCloud()
        pcd_orig.points = o3d.utility.Vector3dVector(original)
        pcd_orig.colors = o3d.utility.Vector3dVector(colors_orig)
        vis.add_geometry(pcd_orig)

        # Mirrored scan (gray, semi-transparent via reduced opacity — open3d doesn't support alpha for points directly)
        pcd_mir = o3d.geometry.PointCloud()
        pcd_mir.points = o3d.utility.Vector3dVector(mirrored)
        pcd_mir.colors = o3d.utility.Vector3dVector(np.full((len(mirrored), 3), 0.5, dtype=np.float64))
        vis.add_geometry(pcd_mir)

        # Transformed mirrored (colored by distance to original)
        pcd_orig_t = o3d.geometry.PointCloud()
        pcd_orig_t.points = o3d.utility.Vector3dVector(original)
        pcd_mir_t = o3d.geometry.PointCloud()
        pcd_mir_t.points = o3d.utility.Vector3dVector(mirrored)
        pcd_mir_t.transform(transform)

        dists = np.array(pcd_mir_t.compute_point_cloud_distance(pcd_orig_t))
        dist_max = np.percentile(dists, 95)
        if dist_max > 0:
            dist_colors = np.clip(dists / dist_max, 0, 1)
            aligned_colors = np.zeros((len(dists), 3), dtype=np.float64)
            aligned_colors[:, 0] = dist_colors
            aligned_colors[:, 2] = 1.0 - dist_colors
        else:
            aligned_colors = np.ones((len(dists), 3), dtype=np.float64) * 0.5

        pcd_aligned = o3d.geometry.PointCloud()
        pcd_aligned.points = o3d.utility.Vector3dVector(mirrored)
        pcd_aligned.transform(transform)
        pcd_aligned.colors = o3d.utility.Vector3dVector(aligned_colors)
        vis.add_geometry(pcd_aligned)

        opt = vis.get_render_option()
        opt.point_size = point_size
        opt.background_color = np.array([0.05, 0.05, 0.05])

        all_verts = np.vstack([original, mirrored])
        center = np.mean(all_verts, axis=0)
        extent = max(np.ptp(all_verts, axis=0))
        if extent == 0:
            extent = 1.0
        cam_params = vis.get_view_control().convert_to_camera_parameters()
        cam_params.extrinsic = _look_at_matrix(center, extent)
        vis.get_view_control().convert_from_camera_parameters(cam_params)

        return vis


# ---------------------------------------------------------------------------
# Convenience functions for main.py
# ---------------------------------------------------------------------------

def visualize_scan(
    vertices: np.ndarray,
    colors: Optional[np.ndarray] = None,
    title: str = "3D Body Scan",
    point_size: float = 2.0,
) -> None:
    """Open interactive viewer for a raw scan (main.py compat alias)."""
    import open3d as o3d

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(vertices)
    if colors is not None:
        c = colors.copy()
        if c.dtype == np.uint8:
            c = c.astype(np.float64) / 255.0
        pcd.colors = o3d.utility.Vector3dVector(c)

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=title, width=1280, height=720)
    vis.add_geometry(pcd)

    opt = vis.get_render_option()
    opt.point_size = point_size
    opt.background_color = np.array([0.05, 0.05, 0.05])

    center = np.mean(vertices, axis=0)
    extent = max(np.ptp(vertices, axis=0))
    if extent == 0:
        extent = 1.0
    cam_params = vis.get_view_control().convert_to_camera_parameters()
    cam_params.extrinsic = _look_at_matrix(center, extent)
    vis.get_view_control().convert_from_camera_parameters(cam_params)

    vis.run()
    vis.destroy_window()


def visualize_aligned(
    original: np.ndarray,
    mirrored: np.ndarray,
    transform: np.ndarray,
    labels: Optional[np.ndarray] = None,
    point_size: float = 2.0,
) -> None:
    """Open alignment comparison viewer (main.py compat alias)."""
    viz = BodyPartVisualizer(num_classes=8 if labels is not None else 1)
    vis = viz.show_aligned(original, mirrored, transform, labels=labels, point_size=point_size)
    vis.run()
    vis.destroy_window()


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class VisualizationScene:
    """A complete visualization scene with multiple point clouds."""

    # Point clouds: list of (vertices, colors, name)
    clouds: list = field(default_factory=list)

    # Body part segmentation overlay (optional)
    segmented_cloud: Optional[Tuple[np.ndarray, np.ndarray, str]] = None

    # Camera parameters for consistent viewing
    look_at: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))
    eye_offset: np.ndarray = field(default_factory=lambda: np.array([1.5, 1.0, 1.5]))

    def add_cloud(self, vertices: np.ndarray, colors: Optional[np.ndarray] = None,
                  name: str = "cloud", opacity: float = 1.0):
        """Add a point cloud to the scene."""
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError(f"vertices must be (N, 3), got {vertices.shape}")

        if colors is None:
            # Default: light gray
            colors = np.full((len(vertices), 3), 0.7, dtype=np.float64)
        elif colors.dtype == np.uint8:
            colors = colors.astype(np.float64) / 255.0

        self.clouds.append((vertices, colors, name, opacity))

    def get_body_part_colors(self, labels: np.ndarray,
                             body_part_names: list) -> np.ndarray:
        """Generate RGB colors from segmentation labels."""
        from src.segmentation import BODY_PART_COLORS

        colors = np.zeros((len(labels), 3), dtype=np.float64)
        for label_idx, name in enumerate(body_part_names):
            mask = labels == label_idx
            if np.any(mask):
                rgb = BODY_PART_COLORS[name].astype(np.float64) / 255.0
                colors[mask] = rgb

        return colors


# ---------------------------------------------------------------------------
# Open3D visualization functions
# ---------------------------------------------------------------------------

def visualize_single_cloud(vertices: np.ndarray,
                           colors: Optional[np.ndarray] = None,
                           title: str = "3D Body Scan",
                           point_size: int = 5) -> bool:
    """Display a single point cloud in an interactive Open3D window.

    Args:
        vertices: Vertex array (N, 3).
        colors: Optional RGB colors (N, 3), values 0-1.
        title: Window title.
        point_size: Size of rendered points.

    Returns:
        True if the window was closed successfully.
    """
    import open3d as o3d

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(vertices.astype(np.float64))

    if colors is not None:
        if colors.dtype == np.uint8:
            colors = colors.astype(np.float64) / 255.0
        pcd.colors = o3d.utility.Vector3dVector(colors)

    # Center the view on the cloud
    center = np.mean(vertices, axis=0)
    extent = np.max(np.ptp(vertices, axis=0))

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=title, width=1280, height=720)
    vis.add_geometry(pcd)

    # Set camera parameters
    opt = vis.get_render_option()
    opt.point_size = point_size
    opt.background_color = np.array([0.05, 0.05, 0.05])

    view_ctl = vis.get_view_control()
    cam_params = view_ctl.convert_to_camera_parameters()
    # Position camera to look at the center from an oblique angle
    cam_params.extrinsic = _look_at_matrix(center, extent)
    view_ctl.convert_from_camera_parameters(cam_params)

    vis.run()
    vis.destroy_window()
    return True


def visualize_comparison(original: np.ndarray, mirrored: np.ndarray,
                         original_colors: Optional[np.ndarray] = None,
                         mirrored_colors: Optional[np.ndarray] = None,
                         title: str = "Original vs Mirrored") -> bool:
    """Display original and mirrored scans side by side.

    Args:
        original: Original scan vertices (N, 3).
        mirrored: Mirrored scan vertices (M, 3).
        original_colors: Optional colors for original.
        mirrored_colors: Optional colors for mirrored.
        title: Window title.

    Returns:
        True if the window was closed successfully.
    """
    import open3d as o3d

    scene = VisualizationScene()
    scene.add_cloud(original, original_colors, "original", opacity=0.8)
    scene.add_cloud(mirrored, mirrored_colors, "mirrored", opacity=0.5)

    return visualize_scene(scene, title=title)


def visualize_segmentation(vertices: np.ndarray, labels: np.ndarray,
                           body_part_names: list,
                           original_colors: Optional[np.ndarray] = None,
                           title: str = "Segmented Body Scan") -> bool:
    """Display a segmented body scan with color-coded body parts.

    Args:
        vertices: Vertex array (N, 3).
        labels: Per-vertex labels (N,), values 0-7.
        body_part_names: List of body part names for each label.
        original_colors: Optional original vertex colors (faded background).
        title: Window title.

    Returns:
        True if the window was closed successfully.
    """
    import open3d as o3d

    # Generate colors from labels
    seg_colors = np.zeros((len(labels), 3), dtype=np.float64)
    from src.segmentation import BODY_PART_COLORS

    for label_idx, name in enumerate(body_part_names):
        mask = labels == label_idx
        if np.any(mask):
            rgb = BODY_PART_COLORS[name].astype(np.float64) / 255.0
            seg_colors[mask] = rgb

    # Create scene with original (faded) + segmentation overlay
    scene = VisualizationScene()
    scene.add_cloud(vertices, original_colors, "original_faded", opacity=0.3)
    scene.add_cloud(vertices, seg_colors, "segmentation", opacity=1.0)

    return visualize_scene(scene, title=title)


def visualize_icp_comparison(original: np.ndarray, mirrored: np.ndarray,
                              aligned_mirrored: np.ndarray,
                              original_colors: Optional[np.ndarray] = None,
                              title: str = "ICP Alignment: Before vs After") -> bool:
    """Display ICP alignment result: original, pre-alignment mirror, post-alignment.

    Three views are shown:
    1. Original scan (left)
    2. Mirrored scan before alignment (center, semi-transparent)
    3. Mirrored scan after alignment (right, colored by distance to original)

    Args:
        original: Original scan vertices (N, 3).
        mirrored: Mirrored scan vertices (M, 3), unaligned.
        aligned_mirrored: Mirrored scan after ICP transformation (M, 3).
        original_colors: Optional colors for original.
        title: Window title.

    Returns:
        True if the window was closed successfully.
    """
    import open3d as o3d

    # Color aligned mirror by distance to original
    pcd_orig = o3d.geometry.PointCloud()
    pcd_orig.points = o3d.utility.Vector3dVector(original.astype(np.float64))
    pcd_aligned = o3d.geometry.PointCloud()
    pcd_aligned.points = o3d.utility.Vector3dVector(aligned_mirrored.astype(np.float64))

    # Compute distances from aligned mirror to original (sample)
    dists = np.array(pcd_aligned.compute_point_cloud_distance(pcd_orig))
    dist_max = np.percentile(dists, 95)
    if dist_max > 0:
        dist_colors = np.clip(dists / dist_max, 0, 1)
        # Blue (close) → Red (far)
        aligned_colors = np.zeros((len(dists), 3), dtype=np.float64)
        aligned_colors[:, 0] = dist_colors       # red channel: high = far
        aligned_colors[:, 2] = 1.0 - dist_colors  # blue channel: high = close
    else:
        aligned_colors = np.ones((len(dists), 3), dtype=np.float64) * 0.5

    scene = VisualizationScene()
    scene.add_cloud(original, original_colors, "original", opacity=1.0)
    scene.add_cloud(mirrored, None, "mirrored_before", opacity=0.3)
    scene.add_cloud(aligned_mirrored, aligned_colors, "aligned_after", opacity=0.8)

    return visualize_scene(scene, title=title)


def visualize_scene(scene: VisualizationScene,
                    title: str = "3D Scene",
                    save_path: Optional[str] = None) -> bool:
    """Render a complete visualization scene with all clouds.

    Args:
        scene: VisualizationScene containing multiple point clouds.
        title: Window title.
        save_path: Optional path to save a screenshot as PNG.

    Returns:
        True if the window was closed successfully.
    """
    import open3d as o3d

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=title, width=1400, height=800)

    for vertices, colors, name, opacity in scene.clouds:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(vertices.astype(np.float64))
        if colors is not None:
            c = colors.copy()
            if c.dtype == np.uint8:
                c = c.astype(np.float64) / 255.0
            c[:, 3] = opacity  # Add alpha via color modification
            pcd.colors = o3d.utility.Vector3dVector(c)
        vis.add_geometry(pcd)

    opt = vis.get_render_option()
    opt.point_size = 6
    opt.background_color = np.array([0.05, 0.05, 0.08])
    opt.light_on = False

    # Center view on all clouds
    all_vertices = np.vstack([v for v, _, _, _ in scene.clouds])
    center = np.mean(all_vertices, axis=0)
    extent = np.max(np.ptp(all_vertices, axis=0))

    cam_params = vis.get_view_control().convert_to_camera_parameters()
    cam_params.extrinsic = _look_at_matrix(center, extent)
    vis.get_view_control().convert_from_camera_parameters(cam_params)

    vis.run()

    if save_path is not None:
        # Capture screenshot
        import PIL.Image
        img = vis.capture_screen_float_buffer(do_render=True)
        img_pil = PIL.Image.fromarray(
            (np.asarray(img) * 255).astype(np.uint8), "RGB"
        )
        img_pil.save(save_path)
        logger.info(f"Screenshot saved to {save_path}")

    vis.destroy_window()
    return True


# ---------------------------------------------------------------------------
# Helper: camera extrinsic matrix for look-at
# ---------------------------------------------------------------------------

def _look_at_matrix(target: np.ndarray, extent: float) -> np.ndarray:
    """Build a 4×4 extrinsic matrix that looks at *target* from an oblique angle.

    The camera is positioned at target + (extent, extent*0.7, extent*1.2)
    and looks toward the target point.
    """
    eye = target + np.array([extent * 1.2, extent * 0.7, extent * 1.5])

    # Forward vector
    forward = target - eye
    forward /= np.linalg.norm(forward)

    # Right vector (cross with up)
    right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)

    # True up vector
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)

    # Rotation matrix (columns are basis vectors)
    R = np.column_stack([right, up, -forward])

    # Translation: R^T * (-eye)
    t = -R.T @ eye

    extrinsic = np.eye(4)
    extrinsic[:3, :3] = R
    extrinsic[:3, 3] = t

    return extrinsic


# ---------------------------------------------------------------------------
# Batch visualization utilities
# ---------------------------------------------------------------------------

def visualize_multiple_scans(scan_paths: list, output_dir: str = "viz_output") -> None:
    """Visualize multiple PLY scans and save screenshots.

    Args:
        scan_paths: List of paths to PLY files.
        output_dir: Directory to save output images.
    """
    from src.io import load_ply

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    for path in scan_paths:
        vertices = load_ply(path)
        colors = None  # Default gray

        out_path = Path(output_dir) / f"{Path(path).stem}_viz.png"
        visualize_single_cloud(
            vertices, colors=colors,
            title=f"Scan: {Path(path).name}",
            save_path=str(out_path),
        )
        logger.info(f"Saved visualization to {out_path}")


def create_comparison_image(original_path: str, mirrored_path: str,
                            aligned_path: Optional[str] = None,
                            output_path: str = "comparison.png") -> None:
    """Create a comparison image showing original, mirrored, and optionally aligned scans.

    Args:
        original_path: Path to original PLY.
        mirrored_path: Path to mirrored PLY.
        aligned_path: Optional path to aligned (ICP-registered) PLY.
        output_path: Output PNG path.
    """
    from src.io import load_ply

    original = load_ply(original_path)
    mirrored = load_ply(mirrored_path)

    if aligned_path is not None:
        aligned = load_ply(aligned_path)
        visualize_icp_comparison(
            original, mirrored, aligned,
            title="ICP Alignment Result",
            save_path=output_path,
        )
    else:
        visualize_comparison(
            original, mirrored,
            title="Original vs Mirrored",
            save_path=output_path,
        )
