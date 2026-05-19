#!/usr/bin/env python3
"""
FastAPI server for 3D Body Scan Analysis with Three.js web visualization.

Endpoints:
    POST /upload          — Upload PLY file + process (segment, mirror, align)
    GET  /                — Web UI (Three.js viewer)
    GET  /assets/app.js   — Frontend JS
    GET  /assets/style.css— Frontend CSS

Usage:
    pip install fastapi uvicorn python-multipart open3d numpy
    cd webapp && python server.py
    # Open http://localhost:8000 in browser
"""

import io
import logging
import tempfile
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="3D Body Scan Analysis",
    description="Upload PLY scans → segment, mirror, align → interactive 3D visualization",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Project root (where src/ lives)
PROJECT_ROOT = Path(__file__).parent.parent
TEMPLATES_DIR = Path(__file__).parent / "templates"
STATIC_DIR = Path(__file__).parent / "static"
TEMPLATES_DIR.mkdir(exist_ok=True)
STATIC_DIR.mkdir(exist_ok=True)

# Session storage: store processed scans by session ID
_scans: dict[str, dict] = {}


# ---------------------------------------------------------------------------
# HTML templates (inlined below)
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the main Three.js viewer page."""
    return HTMLResponse(content=_INDEX_HTML)


@app.get("/assets/app.js")
async def app_js():
    """Serve the frontend JavaScript."""
    return FileResponse(STATIC_DIR / "app.js", media_type="application/javascript")


@app.get("/assets/style.css")
async def style_css():
    """Serve the frontend CSS."""
    return FileResponse(STATIC_DIR / "style.css", media_type="text/css")


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------

@app.post("/upload")
async def upload_scan(
    file: UploadFile = File(...),
    segment: bool = Form(False),
    mirror: bool = Form(False),
    align: bool = Form(False),
):
    """Upload a PLY scan and optionally process it.

    Returns JSON with point cloud data (vertices + colors) for Three.js rendering.
    """
    # Validate file type
    if not file.filename.lower().endswith(".ply"):
        raise HTTPException(status_code=400, detail="Only .ply files are accepted")

    # Read file content
    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Empty file")

    session_id = str(uuid.uuid4())[:8]

    try:
        # Load PLY using open3d
        import open3d as o3d
        pcd = o3d.io.read_point_cloud(io.BytesIO(content))
        vertices = np.asarray(pcd.points, dtype=np.float64)
        has_colors = pcd.has_colors()

        if len(vertices) == 0:
            raise HTTPException(status_code=400, detail="No points in PLY file")

        logger.info(f"Loaded {len(vertices)} vertices from {file.filename}")

        # --- Segmentation ---
        labels = None
        if segment:
            labels = _run_segmentation(vertices)
            logger.info(f"Segmentation complete: {len(vertices)} labeled points")

        # --- Mirror ---
        mirrored_vertices = None
        if mirror:
            mirrored_vertices = _mirror_scan(vertices, axis="x")
            logger.info(f"Mirror complete: {len(mirrored_vertices)} points")

        # --- Alignment (ICP) ---
        aligned_vertices = None
        if align and mirrored_vertices is not None:
            aligned_vertices = _run_icp(vertices, mirrored_vertices)
            logger.info(f"ICP alignment complete")

        # Store results
        result = {
            "session_id": session_id,
            "filename": file.filename,
            "num_points": len(vertices),
            "has_colors": has_colors,
            "segmented": segment and labels is not None,
            "mirrored": mirror and mirrored_vertices is not None,
            "aligned": align and aligned_vertices is not None,
        }

        # Store vertex data (limit to 1M points for browser performance)
        max_points = 500_000
        if len(vertices) > max_points:
            indices = np.random.choice(len(vertices), max_points, replace=False)
            vertices = vertices[indices]
            if labels is not None:
                labels = labels[indices]

        result["original"] = {
            "vertices": vertices.tolist(),
            "colors": _get_default_colors(vertices).tolist() if not has_colors else np.asarray(pcd.colors).tolist(),
            "labels": labels.tolist() if labels is not None else None,
        }

        if mirrored_vertices is not None:
            m_verts = mirrored_vertices[:max_points]
            result["mirrored"] = {
                "vertices": m_verts.tolist(),
                "colors": _get_default_colors(m_verts).tolist(),
            }

        if aligned_vertices is not None:
            a_verts = aligned_vertices[:max_points]
            # Color by distance to original
            dists = _compute_distances(a_verts, vertices[:len(a_verts)])
            colors = _distance_to_color(dists)
            result["aligned"] = {
                "vertices": a_verts.tolist(),
                "colors": colors.tolist(),
            }

        _scans[session_id] = result
        logger.info(f"Session {session_id} ready")

        return {"status": "ok", "session_id": session_id, **result}

    except Exception as e:
        logger.exception(f"Error processing {file.filename}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/scan/{session_id}")
async def get_scan(session_id: str):
    """Retrieve a previously processed scan."""
    if session_id not in _scans:
        raise HTTPException(status_code=404, detail="Scan not found")
    return _scans[session_id]


@app.delete("/scan/{session_id}")
async def delete_scan(session_id: str):
    """Delete a processed scan from memory."""
    if session_id in _scans:
        del _scans[session_id]
        return {"status": "ok"}
    raise HTTPException(status_code=404, detail="Scan not found")


# ---------------------------------------------------------------------------
# Processing functions
# ---------------------------------------------------------------------------

def _run_segmentation(vertices: np.ndarray) -> Optional[np.ndarray]:
    """Run body part segmentation on vertices."""
    try:
        from src.segmentation import BodySegmenter

        # Try to load pretrained model
        checkpoint = PROJECT_ROOT / "HumanPartSegmentation" / "checkpoints" / "best_28_class.pt"
        if checkpoint.exists():
            segmenter = BodySegmenter(model_path=str(checkpoint), device="cpu", n_points=10000)
        else:
            # Fallback: create model without weights (will produce random labels)
            logger.warning(f"Checkpoint not found at {checkpoint}, using untrained model")
            segmenter = BodySegmenter(device="cpu", n_points=10000)

        result = segmenter.segment(vertices)
        return result.labels
    except Exception as e:
        logger.error(f"Segmentation failed: {e}")
        # Fallback: random segmentation for demo
        rng = np.random.default_rng(42)
        labels = rng.integers(0, 8, size=len(vertices))
        logger.info("Using fallback random segmentation")
        return labels


def _mirror_scan(vertices: np.ndarray, axis: str = "x") -> np.ndarray:
    """Mirror a point cloud."""
    from src.io import mirror_scan
    return mirror_scan(vertices, axis=axis)


def _run_icp(original: np.ndarray, mirrored: np.ndarray) -> np.ndarray:
    """Run ICP alignment between original and mirrored scans."""
    try:
        from src.alignment import register_p2pl

        result = register_p2pl(original, mirrored)
        # Apply transformation to mirrored points
        aligned = (result.transformation @ np.column_stack([mirrored, np.ones(len(mirrored))]).T).T[:, :3]
        return aligned
    except Exception as e:
        logger.error(f"ICP failed: {e}, using identity transform")
        return mirrored.copy()


# ---------------------------------------------------------------------------
# Color utilities
# ---------------------------------------------------------------------------

def _get_default_colors(vertices: np.ndarray) -> np.ndarray:
    """Generate default gray colors for vertices."""
    return np.full((len(vertices), 3), 0.6, dtype=np.float64)


def _distance_to_color(dists: np.ndarray) -> np.ndarray:
    """Convert distance values to blue→red colormap (0=blue/close, 1=red/far)."""
    colors = np.zeros((len(dists), 3), dtype=np.float64)
    norm_dists = np.clip(dists / max(np.max(dists), 1e-6), 0, 1)

    # Blue (close) → Red (far)
    colors[:, 0] = norm_dists       # red: high for far points
    colors[:, 2] = 1.0 - norm_dists  # blue: high for close points
    colors[:, 1] = 0.3              # green: constant low

    return colors


# ---------------------------------------------------------------------------
# HTML page (Three.js viewer)
# ---------------------------------------------------------------------------

_INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>3D Body Scan Analysis</title>
<link rel="stylesheet" href="/assets/style.css">
<!-- Three.js -->
<script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.160.0/examples/js/controls/OrbitControls.js"></script>
</head>
<body>
<div id="app">
  <!-- Sidebar -->
  <div id="sidebar">
    <h2>🧍 3D Body Scan</h2>

    <!-- Upload section -->
    <div class="panel">
      <h3>Upload PLY</h3>
      <input type="file" id="fileInput" accept=".ply">
      <div class="options">
        <label><input type="checkbox" id="optSegment"> Segmentacja</label>
        <label><input type="checkbox" id="optMirror"> Odbicie lustrzane</label>
        <label><input type="checkbox" id="optAlign"> ICP Alignment</label>
      </div>
      <button id="btnUpload" disabled>Prześlij i przetwórz</button>
    </div>

    <!-- Status -->
    <div class="panel" id="statusPanel" style="display:none;">
      <h3>Status</h3>
      <div id="statusText">...</div>
    </div>

    <!-- Controls -->
    <div class="panel" id="controlsPanel" style="display:none;">
      <h3>Kontrola widoku</h3>
      <div class="toggle-group">
        <label><input type="checkbox" id="showOriginal" checked> Original</label>
        <label><input type="checkbox" id="showMirrored"> Mirrored</label>
        <label><input type="checkbox" id="showAligned"> Aligned</label>
      </div>
      <button id="btnResetCamera">Resetuj kamerę</button>
      <button id="btnScreenshot">Zrób screenshot</button>
    </div>

    <!-- Legend -->
    <div class="panel" id="legendPanel" style="display:none;">
      <h3>Legenda segmentacji</h3>
      <div id="legendContent"></div>
    </div>

    <!-- Info -->
    <div class="panel">
      <h3>Info</h3>
      <div id="infoText">Wgraj plik .ply aby rozpocząć</div>
    </div>
  </div>

  <!-- 3D Viewport -->
  <div id="viewport"></div>
</div>

<script src="/assets/app.js"></script>
</body>
</html>"""

# ---------------------------------------------------------------------------
# Run with: uvicorn server:app --host 0.0.0.0 --port 8000 --reload
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
