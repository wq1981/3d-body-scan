"""
PLY I/O and Point Cloud Transformation Module
==============================================

Provides core PLY file reading/writing (pure NumPy, no open3d dependency),
point cloud normalization, mirroring, and subsampling utilities for 3D human
body scans.

Supports both ASCII and binary PLY formats (little-endian and big-endian).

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


# ---------------------------------------------------------------------------
# PLY format constants
# ---------------------------------------------------------------------------
# PLY format constants
# Maps PLY type names → numpy dtype string with byte order prefix
PLY_DTYPE_STR = {
    "char":     "<i1",  "uchar":    "<u1",
    "short":    "<i2",  "ushort":   "<u2",
    "int":      "<i4",  "uint":     "<u4",
    "float":    "<f4",  "double":   "<f8",
}

# Maps PLY type names → numpy dtype objects (for reference)
PLY_TYPES = {
    "char": np.int8, "uchar": np.uint8,
    "short": np.int16, "ushort": np.uint16,
    "int": np.int32, "uint": np.uint32,
    "float": np.float32, "double": np.float64,
}

# Map common PLY color property names to standard names
COLOR_PROPS = {"red", "green", "blue", "alpha", "r", "g", "b", "a"}


# ---------------------------------------------------------------------------
# Pure NumPy PLY Reader (ASCII + Binary)
# ---------------------------------------------------------------------------

def _parse_ply_header(text: str) -> Tuple[dict, int]:
    """Parse PLY header and return (header_dict, line_index_after_header)."""
    lines = text.split("\n")
    header = {
        "format": None,
        "version": None,
        "elements": [],
        "line_start": 0,
    }

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1

        if line == "end_header":
            header["line_start"] = i
            break

        parts = line.split()
        if not parts:
            continue

        if line.startswith("ply"):
            pass  # Skip
        elif line.startswith("format"):
            header["format"] = parts[1]  # ascii / binary_little_endian / binary_big_endian
            if len(parts) > 2:
                header["version"] = parts[2]
        elif line.startswith("element"):
            elem_name = parts[1]
            elem_count = int(parts[2])
            elem_props = []
            # Read property lines until next element or end_header
            while i < len(lines):
                pline = lines[i].strip()
                if pline.startswith("element ") or pline == "end_header":
                    break
                if pline.startswith("property"):
                    prop_type = pline.split()[1]
                    prop_name = pline.split()[2]
                    elem_props.append({"type": prop_type, "name": prop_name})
                i += 1
            header["elements"].append({"name": elem_name, "count": elem_count, "properties": elem_props})

    return header, header["line_start"]


def _read_binary_ply(filepath: Path) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Read a binary PLY file and return (vertices, colors)."""
    with open(filepath, "rb") as f:
        raw = f.read()

    # Find end_header marker
    header_end = raw.find(b"end_header")
    if header_end == -1:
        raise ValueError("Invalid PLY: no 'end_header' found")

    # Parse header text
    header_text = raw[:header_end].decode("latin-1")
    header, line_start = _parse_ply_header(header_text)

    if not header["elements"]:
        raise ValueError(f"PLY has no elements (format={header['format']})")

    # Determine byte order from format
    fmt = header["format"]
    if "big_endian" in str(fmt):
        byte_order = ">"
    else:
        byte_order = "<"

    # Read data after header
    data_start = header_end + len(b"end_header\n")
    data = raw[data_start:]

    vertices = None
    colors = None

    for elem in header["elements"]:
        if elem["name"] not in ("vertex", "point"):
            continue

        # Build numpy dtype for this element
        dtypes = []
        for prop in elem["properties"]:
            dtype_str = PLY_DTYPE_STR.get(prop["type"], "<f4")
            dtypes.append((prop["name"], byte_order + dtype_str[1:]))

        if not dtypes:
            continue

        # Read all vertices of this element
        count = min(elem["count"], len(data) // np.dtype(dtypes).itemsize)
        records = np.frombuffer(data[:count * np.dtype(dtypes).itemsize], dtype=dtypes)

        # Extract x, y, z coordinates
        x_key = next((k for k in ("x", "px", "pos_x") if k in records.dtype.names), None)
        y_key = next((k for k in ("y", "py", "pos_y") if k in records.dtype.names), None)
        z_key = next((k for k in ("z", "pz", "pos_z") if k in records.dtype.names), None)

        if x_key and y_key and z_key:
            vertices = np.column_stack([
                records[x_key].astype(np.float64),
                records[y_key].astype(np.float64),
                records[z_key].astype(np.float64),
            ])

        # Extract colors (red, green, blue)
        r_keys = [k for k in ("red", "r") if k in records.dtype.names]
        g_keys = [k for k in ("green", "g") if k in records.dtype.names]
        b_keys = [k for k in ("blue", "b") if k in records.dtype.names]

        if r_keys and g_keys and b_keys:
            r = records[r_keys[0]].astype(np.float64)
            g = records[g_keys[0]].astype(np.float64)
            b = records[b_keys[0]].astype(np.float64)

            # Detect if values are 0-1 (float) or 0-255 (uint)
            max_val = max(r.max(), g.max(), b.max())
            if max_val > 1.0:
                colors = np.column_stack([r, g, b]) / 255.0
            else:
                colors = np.column_stack([r, g, b])

        break

    if vertices is None:
        raise ValueError("Could not find vertex coordinates in PLY file")

    return vertices, colors


def _read_ascii_ply(filepath: Path) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Read an ASCII PLY file and return (vertices, colors)."""
    with open(filepath, "r") as f:
        text = f.read()

    header, line_start = _parse_ply_header(text)
    if not header["elements"]:
        raise ValueError(f"PLY has no elements (format={header['format']})")

    # Parse data lines after header
    data_lines = text.split("\n")[line_start:]
    data_lines = [l.strip() for l in data_lines if l.strip()]

    # Find vertex element
    vertex_elem = None
    for elem in header["elements"]:
        if elem["name"] in ("vertex", "point"):
            vertex_elem = elem
            break

    if not vertex_elem:
        raise ValueError("No vertex element found")

    # Identify coordinate and color property indices
    x_idx = y_idx = z_idx = None
    r_idx = g_idx = b_idx = None

    for i, prop in enumerate(vertex_elem["properties"]):
        name = prop["name"].lower()
        if name in ("x", "px"):
            x_idx = i
        elif name in ("y", "py"):
            y_idx = i
        elif name in ("z", "pz"):
            z_idx = i
        elif name in ("red", "r"):
            r_idx = i
        elif name in ("green", "g"):
            g_idx = i
        elif name in ("blue", "b"):
            b_idx = i

    if x_idx is None or y_idx is None or z_idx is None:
        raise ValueError(f"Cannot find 3D coordinates (need x,y,z). Found: {[p['name'] for p in vertex_elem['properties']]}")

    vertices_list = []
    colors_list = []
    has_colors = r_idx is not None and g_idx is not None and b_idx is not None

    for line in data_lines:
        parts = line.split()
        if len(parts) < 3:
            continue
        x, y, z = float(parts[x_idx]), float(parts[y_idx]), float(parts[z_idx])
        vertices_list.append([x, y, z])
        if has_colors:
            colors_list.append([float(parts[r_idx]), float(parts[g_idx]), float(parts[b_idx])])

    vertices = np.array(vertices_list, dtype=np.float64)

    if colors_list:
        colors = np.array(colors_list, dtype=np.float64)
        max_val = max(colors.max(), 0)
        if max_val > 1.0:
            colors /= 255.0
    else:
        colors = None

    return vertices, colors


def load_ply(path: Union[str, Path], with_color: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, Optional[np.ndarray]]]:
    """Load a PLY file (ASCII or binary) and return vertex coordinates.

    Pure NumPy implementation — no open3d dependency.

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

    # Detect format by reading first bytes
    with open(path, "rb") as f:
        magic = f.read(20).decode("latin-1").strip()

    if "ascii" in magic.lower():
        vertices, colors = _read_ascii_ply(path)
    else:
        vertices, colors = _read_binary_ply(path)

    if len(vertices) == 0:
        raise ValueError(f"PLY file has no vertices: {path}")

    if not with_color:
        return vertices

    return vertices, colors


# ---------------------------------------------------------------------------
# Pure NumPy PLY Writer
# ---------------------------------------------------------------------------

def save_ply(
    path: Union[str, Path],
    vertices: np.ndarray,
    colors: Optional[np.ndarray] = None,
):
    """Save vertex coordinates (and optional colours) to a binary PLY file.

    Pure NumPy implementation — no open3d dependency.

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

    N = len(vertices)
    byte_order = "<"  # little-endian

    # Build header
    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {N}",
        "property float x",
        "property float y",
        "property float z",
    ]

    if colors is not None:
        header_lines += [
            "property uchar red",
            "property uchar green",
            "property uchar blue",
        ]

    header_lines.append("end_header")
    header_text = "\n".join(header_lines) + "\n"

    # Build vertex data
    dtypes = [("x", byte_order + "f4"), ("y", byte_order + "f4"), ("z", byte_order + "f4")]
    if colors is not None:
        dtypes += [
            ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ]

    data = np.zeros(N, dtype=dtypes)
    data["x"] = vertices[:, 0].astype(np.float32)
    data["y"] = vertices[:, 1].astype(np.float32)
    data["z"] = vertices[:, 2].astype(np.float32)

    if colors is not None:
        c = colors.copy()
        if c.dtype != np.uint8:
            c = np.clip(c * 255.0, 0, 255).astype(np.uint8)
        data["red"] = c[:, 0]
        data["green"] = c[:, 1]
        data["blue"] = c[:, 2]

    # Write file
    with open(path, "wb") as f:
        f.write(header_text.encode("latin-1"))
        f.write(data.tobytes())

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
# Subsampling (pure NumPy — no open3d)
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
            - ``'fps'``      : farthest-point sampling (pure numpy).
            - ``'voxel'``    : voxel-based downsampling.
        random_state: Seed for reproducible uniform sampling.

    Returns:
        np.ndarray of shape (M, 3) where M <= n (or original size if N < n).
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
        # Farthest Point Sampling — pure NumPy
        indices = np.zeros(n, dtype=np.int64)
        distances = np.full(N, np.inf)

        # Start from a random point
        idx = rng.integers(0, N) if random_state is not None else np.random.randint(0, N)
        indices[0] = idx

        for i in range(1, n):
            dists = np.sum((vertices - vertices[idx]) ** 2, axis=1)
            distances = np.minimum(distances, dists)
            idx = np.argmax(distances)
            indices[i] = idx

        return vertices[indices].copy()

    elif method == "voxel":
        # Voxel-based downsampling — pure NumPy
        bbox_min = vertices.min(axis=0)
        bbox_max = vertices.max(axis=0)
        diag = np.linalg.norm(bbox_max - bbox_min)
        if diag == 0:
            return vertices.copy()

        # Estimate voxel size from target point count
        vol = np.prod(bbox_max - bbox_min)
        voxel_size = max((vol / n) ** (1.0 / 3.0), 1e-6)

        # Quantize to voxel grid
        voxel_grid = ((vertices - bbox_min) / voxel_size).astype(np.int64)
        # Create unique voxel IDs
        _, unique_idx = np.unique(voxel_grid, axis=0, return_index=True)
        result = vertices[unique_idx[:n]].copy()

        if len(result) < n:
            # Not enough voxels — pad with nearest neighbors
            remaining = n - len(result)
            rng = np.random.default_rng(random_state)
            extra = rng.choice(len(vertices), size=remaining, replace=True)
            result = np.vstack([result, vertices[extra]])

        return result[:n]

    else:
        raise ValueError(f"Unknown method '{method}'; choose 'uniform', 'fps', or 'voxel'")
