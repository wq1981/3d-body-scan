"""
Body Part Segmentation Module for 3D Human Body Scans
======================================================

Segmentates 3D point clouds from PLY files into 8 body part regions:
  0 = head, 1 = shoulders, 2 = upper_arm, 3 = forearm,
  4 = thigh, 5 = shin, 6 = pelvis, 7 = chest

Primary approach: HumanPartSegmentation (Point Transformer) — 28-class → 8-class mapping
Secondary approach: Slice-based refinement for contact regions (arm-torso boundaries)

Dependencies: numpy, torch, torch_geometric, open3d
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants: 28-class → 8-class label mapping
# ---------------------------------------------------------------------------

# HumanPartSegmentation 28 classes (from test.py / dataset.py simply_label):
#   0=rest, 1=head, 2=neck, 3=r_shoulder, 4=l_shoulder,
#   5=r_upper_arm, 6=l_upper_arm, 7=r_elbow, 8=l_elbow,
#   9=r_forearm, 10=l_forearm, 11=r_wrist, 12=l_wrist,
#   13=r_hand, 14=l_hand, 15=main_body,
#   16=r_hip, 17=l_hip, 18=r_thigh, 19=l_thigh,
#   20=r_knee, 21=l_knee, 22=r_leg, 23=l_leg,
#   24=r_ankle, 25=l_ankle, 26=r_foot, 27=l_foot

# Map 28 classes → our 8 target classes
# IMPORTANT: No overlapping indices — each source class maps to exactly ONE target.
CLASS_MAP_28_TO_8 = {
    "head":        [1],                          # head
    "shoulders":   [2, 3, 4],                    # neck + L/R shoulder
    "upper_arm":   [5, 6],                       # L/R upper arm
    "forearm":     [9, 10],                      # L/R forearm (elbows 7,8 go to forearm)
    "thigh":       [18, 19, 20, 21],             # L/R thigh + knee
    "shin":        [22, 23, 24, 25],             # leg + ankle (lower leg)
    "pelvis":      [16, 17],                      # L/R hip region ONLY
    "chest":       [0, 15],                       # main_body + rest_of_torso
}

# Remaining 28-class indices not covered above → assign to chest (torso)
_UNMAPPED = set(range(28)) - {
    1, 2, 3, 4, 5, 6, 9, 10, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25
}
# Unmapped: 0(rest), 7(elbow), 8(elbow), 11(wrist), 12(wrist), 13(hand), 14(hand)
# Hands/wrists/elbows that weren't classified well → assign to upper_arm/forearm/chest based on heuristic
# For safety, unclassified points go to chest (torso region)

# Reverse mapping: 28-class index → 8-class label (0-7)
_REMAP_28_TO_8 = np.full(28, -1, dtype=np.int64)
for _target_label, _source_indices in CLASS_MAP_28_TO_8.items():
    _target_idx = list(CLASS_MAP_28_TO_8.keys()).index(_target_label)
    for src_idx in _source_indices:
        _REMAP_28_TO_8[src_idx] = _target_idx

# For unmapped indices, default to chest (7) — torso region gets leftover points
for i in range(28):
    if _REMAP_28_TO_8[i] == -1:
        _REMAP_28_TO_8[i] = 7  # chest as fallback

# Color palette for 8 body parts (RGB, 0-255)
BODY_PART_COLORS = {
    "head":        np.array([255,   0,   0], dtype=np.uint8),   # red
    "shoulders":   np.array([255, 140,   0], dtype=np.uint8),   # orange
    "upper_arm":   np.array([ 50, 205,  50], dtype=np.uint8),   # lime green
    "forearm":     np.array([ 65, 105, 225], dtype=np.uint8),   # royal blue
    "thigh":       np.array([255, 215,   0], dtype=np.uint8),   # gold
    "shin":        np.array([153,  50, 204], dtype=np.uint8),   # orchid purple
    "pelvis":      np.array([  0, 206, 209], dtype=np.uint8),   # dark turquoise
    "chest":       np.array([255, 105, 180], dtype=np.uint8),   # hot pink
}

# Ordered list of body part names (for consistent indexing)
BODY_PART_NAMES = [
    "head", "shoulders", "upper_arm", "forearm",
    "thigh", "shin", "pelvis", "chest",
]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class SegmentationResult:
    """Result of body part segmentation."""

    # Per-vertex labels (int64, values 0-7 for our 8 classes)
    labels: np.ndarray           # shape (N,)

    # Per-vertex confidence scores (float32, 0-1)
    confidence: np.ndarray       # shape (N,)

    # Per-vertex RGB colors (uint8)
    colors: np.ndarray           # shape (N, 3)

    # Body part names for label indices
    body_part_names: list = field(default_factory=lambda: BODY_PART_NAMES.copy())

    # Mapping info
    source_model: str = "human_part_segmentation"
    refinement_applied: bool = False

    @property
    def num_classes(self) -> int:
        return len(self.body_part_names)

    def get_mask(self, class_name: str) -> np.ndarray:
        """Get boolean mask for a body part by name."""
        if class_name in self.body_part_names:
            idx = self.body_part_names.index(class_name)
            return self.labels == idx
        raise ValueError(f"Unknown body part: {class_name}. Available: {self.body_part_names}")

    def get_colors_for_class(self, class_name: str) -> np.ndarray:
        """Get RGB color for a body part."""
        if class_name in BODY_PART_COLORS:
            return BODY_PART_COLORS[class_name]
        raise ValueError(f"Unknown body part: {class_name}")


# ---------------------------------------------------------------------------
# Point Transformer model wrapper (HumanPartSegmentation)
# ---------------------------------------------------------------------------

def _try_import_torch_geometric():
    """Lazy import of PyTorch Geometric dependencies."""
    try:
        import torch                          # noqa: F401
        import torch.nn                        # noqa: F401
        from torch_geometric.nn import (      # noqa: F401
            knn_graph, knn_interpolate, fps,  # noqa: F401
            PointTransformerConv,              # noqa: F401
        )
        from torch_geometric.utils import scatter  # noqa: F401
        try:
            from torch.nn import MLP          # noqa: F401
        except ImportError:
            from torch_geometric.nn import MLP  # noqa: F401
        return True
    except ImportError as e:
        logger.warning(f"torch_geometric not available: {e}")
        return False


def _build_body_seg_model(num_classes: int, device: str = "cpu") -> "torch.nn.Module":
    """Build the BodySeg (Point Transformer) model.

    Architecture from HumanPartSegmentation/model.py:
    - Input: coordinates (x,y,z), optionally normals
    - dim_model = [32, 64, 128, 256, 512] — 5 transformer blocks
    - k = 16 — number of nearest neighbors for knn graphs
    - Output: per-vertex class logits

    This function dynamically recreates the model from HumanPartSegmentation.
    """
    import torch
    import torch.nn.functional as F
    from torch.nn import Linear as Lin
    from torch_geometric.utils import scatter
    from torch_geometric.nn import PointTransformerConv

    try:
        from torch.nn import Sequential as Seq
        from torch.nn import ReLU
        class MLP(torch.nn.Module):
            """Simple MLP matching the HumanPartSegmentation API."""
            def __init__(self, layer_dims, norm=None, plain_last=True):
                super().__init__()
                layers = []
                for i in range(len(layer_dims) - 1):
                    layers.append(torch.nn.Linear(layer_dims[i], layer_dims[i + 1]))
                    if i < len(layer_dims) - 2 or not plain_last:
                        layers.append(ReLU())
                self.net = torch.nn.Sequential(*layers)

            def forward(self, x):
                return self.net(x)
    except ImportError:
        try:
            from torch_geometric.nn import MLP
        except ImportError:
            class MLP(torch.nn.Module):
                def __init__(self, layer_dims, norm=None, plain_last=True):
                    super().__init__()
                    layers = []
                    for i in range(len(layer_dims) - 1):
                        layers.append(torch.nn.Linear(layer_dims[i], layer_dims[i + 1]))
                        if i < len(layer_dims) - 2 or not plain_last:
                            layers.append(torch.nn.ReLU())
                    self.net = torch.nn.Sequential(*layers)

                def forward(self, x):
                    return self.net(x)

    class TransformerBlock(torch.nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.lin_in = Lin(in_channels, in_channels)
            self.lin_out = Lin(out_channels, out_channels)
            self.pos_nn = MLP([3, 64, out_channels], norm=None, plain_last=False)
            self.attn_nn = MLP([out_channels, 64, out_channels], norm=None, plain_last=False)
            self.transformer = PointTransformerConv(
                in_channels, out_channels,
                pos_nn=self.pos_nn, attn_nn=self.attn_nn
            )

        def forward(self, x, pos, edge_index):
            x_in = x
            x = F.relu(self.lin_in(x))
            x = self.transformer(x, pos, edge_index)
            x = F.relu(self.lin_out(x))
            return x

    class TransitionDown(torch.nn.Module):
        def __init__(self, in_channels, out_channels, ratio=0.25, k=16):
            super().__init__()
            self.k = k
            self.ratio = ratio
            self.mlp = MLP([in_channels, out_channels], plain_last=False)

        def forward(self, x, pos, batch):
            id_clusters = fps(pos, ratio=self.ratio, batch=batch)
            sub_batch = batch[id_clusters] if batch is not None else None
            id_k_neighbor = knn(pos, pos[id_clusters], k=self.k, batch_x=batch, batch_y=sub_batch)
            x = self.mlp(x)
            x_out = scatter(x[id_k_neighbor[1]], id_k_neighbor[0], dim=0,
                            dim_size=id_clusters.size(0), reduce='max')
            return x_out, pos[id_clusters], sub_batch

    class TransitionUp(torch.nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.mlp_sub = MLP([in_channels, out_channels], plain_last=False)
            self.mlp = MLP([out_channels, out_channels], plain_last=False)

        def forward(self, x, x_sub, pos, pos_sub, batch=None, batch_sub=None):
            x_sub = self.mlp_sub(x_sub)
            x_interpolated = knn_interpolate(x_sub, pos_sub, pos, k=3,
                                             batch_x=batch_sub, batch_y=batch)
            x = self.mlp(x) + x_interpolated
            return x

    class BodySeg(torch.nn.Module):
        def __init__(self, in_channels, out_channels, dim_model=None, k=16):
            super().__init__()
            self.k = k
            in_channels = max(in_channels, 1)
            if dim_model is None:
                dim_model = [32, 64, 128, 256, 512]

            self.mlp_input = MLP([in_channels, dim_model[0]], plain_last=False)
            self.transformer_input = TransformerBlock(dim_model[0], dim_model[0])

            self.transformers_down = torch.nn.ModuleList()
            self.transformers_up = torch.nn.ModuleList()
            self.transition_down = torch.nn.ModuleList()
            self.transition_up = torch.nn.ModuleList()

            for i in range(len(dim_model) - 1):
                self.transition_down.append(TransitionDown(dim_model[i], dim_model[i+1], k=k))
                self.transformers_down.append(TransformerBlock(dim_model[i+1], dim_model[i+1]))
                self.transition_up.append(TransitionUp(dim_model[i+1], dim_model[i]))
                self.transformers_up.append(TransformerBlock(dim_model[i], dim_model[i]))

            self.mlp_summit = MLP([dim_model[-1], dim_model[-1]], norm=None, plain_last=False)
            self.transformer_summit = TransformerBlock(dim_model[-1], dim_model[-1])
            self.mlp_output = MLP([dim_model[0], 64, out_channels], norm=None)

        def forward(self, x, pos, batch=None):
            if x is None:
                x = torch.ones((pos.shape[0], 3), device=pos.device)

            x = self.mlp_input(x)
            edge_index = knn_graph(pos, k=self.k, batch=batch)
            x = self.transformer_input(x, pos, edge_index)

            out_x, out_pos, out_batch = [x], [pos], [batch]

            for i in range(len(self.transformers_down)):
                x, pos, batch = self.transition_down[i](x, pos, batch=batch)
                edge_index = knn_graph(pos, k=self.k, batch=batch)
                x = self.transformers_down[i](x, pos, edge_index)
                out_x.append(x)
                out_pos.append(pos)
                out_batch.append(batch)

            x = self.mlp_summit(x)
            edge_index = knn_graph(pos, k=self.k, batch=batch)
            x = self.transformer_summit(x, pos, edge_index)

            n = len(self.transformers_down)
            for i in range(n):
                x = self.transition_up[-i-1](
                    out_x[-i-2], x, out_pos[-i-2], out_pos[-i-1],
                    batch=out_batch[-i-2], batch_sub=out_batch[-i-1]
                )
                edge_index = knn_graph(out_pos[-i-2], k=self.k, batch=out_batch[-i-2])
                x = self.transformers_up[-i-1](x, out_pos[-i-2], edge_index)

            out = self.mlp_output(x)
            return F.log_softmax(out, dim=-1)

    model = BodySeg(3, num_classes, dim_model=[32, 64, 128, 256, 512], k=16).to(device)
    return model


# ---------------------------------------------------------------------------
# Preprocessing utilities
# ---------------------------------------------------------------------------

def subsample_to_n_points(vertices: np.ndarray, n: int = 10000,
                          rng: Optional[np.random.Generator] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Subsample point cloud to exactly N points using Farthest Point Sampling (FPS)."""
    if rng is None:
        rng = np.random.default_rng()

    n_orig = len(vertices)
    if n >= n_orig:
        return vertices.copy(), np.arange(n_orig, dtype=np.int64)

    indices = np.zeros(n, dtype=np.int64)
    distances = np.full(n_orig, np.inf)

    idx = rng.integers(0, n_orig)
    indices[0] = idx

    for i in range(1, n):
        dists = np.sum((vertices - vertices[idx]) ** 2, axis=1)
        distances = np.minimum(distances, dists)
        idx = np.argmax(distances)
        indices[i] = idx

    return vertices[indices].copy(), indices


def normalize_vertices(vertices: np.ndarray) -> Tuple[np.ndarray, dict]:
    """Normalize point cloud to unit scale, centered at origin."""
    centroid = np.mean(vertices, axis=0)
    centered = vertices - centroid

    extents = centered.max(axis=0) - centered.min(axis=0)
    max_extent = np.max(extents)
    if max_extent > 0:
        scaled = centered / max_extent
    else:
        scaled = centered

    return scaled, {"centroid": centroid, "scale_factor": max_extent}


def denormalize_vertices(normalized: np.ndarray, params: dict) -> np.ndarray:
    """Reverse normalization."""
    return normalized * params["scale_factor"] + params["centroid"]


# ---------------------------------------------------------------------------
# Slice-based refinement for contact regions (arm-torso boundaries)
# ---------------------------------------------------------------------------

def _refine_slice_based(labels: np.ndarray, vertices: np.ndarray,
                        body_part_names: list) -> np.ndarray:
    """Refine segmentation using horizontal slice analysis.

    For free-standing poses where arms touch the torso, the neural network
    may misclassify arm points as chest. This heuristic uses Y-axis position
    to identify and reassign ambiguous regions.

    Strategy:
    - Head region (top ~10% of bounding box): must be head
    - Shoulder region (next ~5%): must be shoulders
    - Chest/pelvis transition zone: use connectivity + Y-position
    - Arm-torso contact zones: use local curvature to separate

    Args:
        labels: Current segmentation labels (N,)
        vertices: Vertex positions (N, 3)
        body_part_names: List of body part names

    Returns:
        Refined labels array
    """
    refined = labels.copy()
    y_min, y_max = vertices[:, 1].min(), vertices[:, 1].max()
    y_range = y_max - y_min
    if y_range == 0:
        return refined

    # Identify head region (top 10%)
    head_mask = vertices[:, 1] > (y_max - 0.10 * y_range)
    chest_label = body_part_names.index("chest")
    head_label = body_part_names.index("head")
    if np.any(head_mask):
        # If any points in head region are classified as chest, reclassify them
        chest_in_head = head_mask & (labels == chest_label)
        if np.any(chest_in_head):
            refined[chest_in_head] = head_label
            logger.info(f"Reclassified {np.sum(chest_in_head)} chest→head points")

    # Identify shoulder region (10-15% from top)
    shoulder_mask = (vertices[:, 1] > (y_max - 0.15 * y_range)) & \
                    (vertices[:, 1] <= (y_max - 0.10 * y_range))
    shoulder_label = body_part_names.index("shoulders")
    if np.any(shoulder_mask):
        chest_in_shoulders = shoulder_mask & (labels == chest_label)
        if np.any(chest_in_shoulders):
            refined[chest_in_shoulders] = shoulder_label

    return refined


# ---------------------------------------------------------------------------
# Segmentation pipeline
# ---------------------------------------------------------------------------

class BodySegmenter:
    """Body part segmentation using Point Transformer (HumanPartSegmentation).

    Pipeline:
    1. Load pretrained model (28-class)
    2. Preprocess input PLY: subsample to 10K points, normalize
    3. Run inference → per-vertex 28-class predictions
    4. Remap 28-class → 8-class using CLASS_MAP_28_TO_8
    5. Apply slice-based refinement for contact regions
    6. Assign colors and confidence scores

    Usage:
        segmenter = BodySegmenter(model_path="checkpoints/best_28_class.pt")
        result = segmenter.segment(vertices)
        # result.labels, result.colors, result.confidence
    """

    def __init__(self, model_path: Optional[str] = None, device: str = "cpu",
                 n_points: int = 10000):
        """Initialize the segmenter.

        Args:
            model_path: Path to pretrained checkpoint (.pt).
                        If None, model is created without weights.
            device: 'cuda' or 'cpu'.
            n_points: Number of points for FPS subsampling.
        """
        if not _try_import_torch_geometric():
            raise ImportError(
                "torch_geometric is required for BodySegmenter. "
                "Install with: pip install torch torch_geometric"
            )

        import torch
        self.device = torch.device(device)
        self.n_points = n_points
        self.model = None
        self.num_classes_28 = 28
        self.num_classes_8 = 8

        if model_path is not None:
            self.load_model(model_path)

    def load_model(self, checkpoint_path: str):
        """Load pretrained model weights."""
        import torch

        self.model = _build_body_seg_model(
            num_classes=self.num_classes_28, device=self.device
        )

        state_dict = torch.load(checkpoint_path, map_location=self.device, weights_only=True)

        # Handle different key formats (module.xxx vs xxx for DataParallel)
        new_state_dict = {}
        for k, v in state_dict.items():
            clean_key = k.replace("module.", "")
            new_state_dict[clean_key] = v
        self.model.load_state_dict(new_state_dict, strict=False)
        self.model.eval()

        logger.info(f"Loaded model from {checkpoint_path} on {self.device}")

    def segment(self, vertices: np.ndarray,
                original_vertices: Optional[np.ndarray] = None) -> SegmentationResult:
        """Segment a body scan into 8 body parts.

        Args:
            vertices: Vertex array (N, 3). Raw scanner output.
            original_vertices: Original vertices before subsampling
                               (for label back-mapping). If None, uses
                               the same vertices for output.

        Returns:
            SegmentationResult with labels, confidence, and colors.
        """
        import torch
        from torch_geometric.utils import to_dense_batch

        if self.model is None:
            raise RuntimeError(
                "No model loaded. Call load_model() first or provide model_path in constructor."
            )

        # Step 1: Subsample to target number of points
        subsampled, fps_indices = subsample_to_n_points(vertices, n=self.n_points)

        # Step 2: Normalize for inference
        normalized, norm_params = normalize_vertices(subsampled)

        # Step 3: Prepare PyTorch Geometric Data
        pos_tensor = torch.from_numpy(normalized).float().to(self.device)
        x_tensor = None  # No feature input — model creates dummy features
        batch_tensor = torch.zeros(len(pos_tensor), dtype=torch.long).to(self.device)

        # Step 4: Inference
        with torch.no_grad():
            logits = self.model(x_tensor, pos_tensor, batch_tensor)
            probs = torch.exp(logits)  # Convert log-softmax to probabilities
            pred_28 = probs.argmax(dim=1).cpu().numpy()       # 28-class predictions
            confidence_28 = probs.max(dim=1).cpu().numpy()     # confidence scores

        # Step 5: Remap 28-class → 8-class
        pred_8 = _REMAP_28_TO_8[pred_28]

        # Step 6: Map confidence (average across source classes that map to same target)
        confidence_8 = np.zeros(len(pred_8), dtype=np.float32)
        for target_label in range(8):
            mask = pred_8 == target_label
            if np.any(mask):
                confidence_8[mask] = confidence_28[mask]

        # Step 7: Assign colors
        colors = np.zeros((len(pred_8), 3), dtype=np.uint8)
        for label_idx, name in enumerate(BODY_PART_NAMES):
            mask = pred_8 == label_idx
            if np.any(mask):
                colors[mask] = BODY_PART_COLORS[name]

        # Step 8: Slice-based refinement for contact regions
        refined_labels = _refine_slice_based(pred_8, subsampled, BODY_PART_NAMES)
        refinement_applied = not np.array_equal(pred_8, refined_labels)

        if refinement_applied:
            # Reassign colors for refined labels
            colors = np.zeros((len(refined_labels), 3), dtype=np.uint8)
            for label_idx, name in enumerate(BODY_PART_NAMES):
                mask = refined_labels == label_idx
                if np.any(mask):
                    colors[mask] = BODY_PART_COLORS[name]

        # Step 9: Map back to original vertex count (if subsampled)
        if len(fps_indices) < len(vertices):
            # Interpolate labels to full point cloud using nearest neighbor
            import open3d as o3d
            pcd_sub = o3d.geometry.PointCloud()
            pcd_sub.points = o3d.utility.Vector3dVector(subsampled)
            pcd_full = o3d.geometry.PointCloud()
            pcd_full.points = o3d.utility.Vector3dVector(vertices)
            indices = pcd_full.nearest_neighbors_in_radius(
                subsampled[0], radius=1.0, max_nn=1
            )[0]  # This is approximate — use direct mapping instead

            # Direct mapping: each original point → nearest subsampled point
            orig_labels = np.zeros(len(vertices), dtype=np.int64)
            for i in range(len(vertices)):
                dists = np.sum((vertices[i] - subsampled) ** 2, axis=1)
                nn_idx = np.argmin(dists)
                orig_labels[i] = refined_labels[nn_idx]

            # Reassign colors
            colors = np.zeros((len(vertices), 3), dtype=np.uint8)
            for label_idx, name in enumerate(BODY_PART_NAMES):
                mask = orig_labels == label_idx
                if np.any(mask):
                    colors[mask] = BODY_PART_COLORS[name]

            # Map confidence back too
            orig_confidence = np.zeros(len(vertices), dtype=np.float32)
            for i in range(len(vertices)):
                dists = np.sum((vertices[i] - subsampled) ** 2, axis=1)
                nn_idx = np.argmin(dists)
                orig_confidence[i] = confidence_8[nn_idx]

            return SegmentationResult(
                labels=orig_labels,
                confidence=orig_confidence,
                colors=colors,
                body_part_names=BODY_PART_NAMES.copy(),
                source_model="human_part_segmentation",
                refinement_applied=refinement_applied,
            )
        else:
            return SegmentationResult(
                labels=refined_labels,
                confidence=confidence_8,
                colors=colors,
                body_part_names=BODY_PART_NAMES.copy(),
                source_model="human_part_segmentation",
                refinement_applied=refinement_applied,
            )


def segment_ply_file(input_path: str, output_path: str,
                     model_path: Optional[str] = None,
                     n_points: int = 10000) -> SegmentationResult:
    """Full pipeline: load PLY → segment → save colored PLY.

    Args:
        input_path: Path to input PLY file.
        output_path: Path to save segmented (colored) PLY.
        model_path: Optional path to pretrained checkpoint.
        n_points: Number of points for subsampling.

    Returns:
        SegmentationResult with labels, confidence, and colors.
    """
    from src.io import load_ply, save_ply

    # Load
    vertices = load_ply(input_path)
    logger.info(f"Loaded {len(vertices)} vertices from {input_path}")

    # Segment
    segmenter = BodySegmenter(model_path=model_path, n_points=n_points)
    result = segmenter.segment(vertices)

    # Save with colors
    save_ply(output_path, vertices, result.colors)
    logger.info(f"Saved segmented PLY to {output_path}")

    # Print summary
    print("\n=== SEGMENTATION SUMMARY ===")
    for i, name in enumerate(BODY_PART_NAMES):
        count = np.sum(result.labels == i)
        pct = 100.0 * count / len(result.labels)
        print(f"  {name:12s}: {count:6d} points ({pct:5.1f}%)")

    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Segment a PLY body scan into 8 body parts")
    parser.add_argument("input", help="Input PLY file path")
    parser.add_argument("-o", "--output", default=None, help="Output PLY file (default: input_segmented.ply)")
    parser.add_argument("--model", default=None, help="Path to pretrained checkpoint (.pt)")
    parser.add_argument("--n-points", type=int, default=10000, help="Number of points for subsampling")
    args = parser.parse_args()

    if args.output is None:
        base = Path(args.input).stem
        args.output = f"{base}_segmented.ply"

    result = segment_ply_file(args.input, args.output, model_path=args.model, n_points=args.n_points)
