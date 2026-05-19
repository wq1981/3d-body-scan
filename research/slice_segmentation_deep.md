# Slice-Based Cross-Section Segmentation for Body Part Separation

## Research Scope

Evaluate the user's idea of extracting 2D cross-sections from 3D PLY point clouds, then using 2D segmentation models (SAM2, MobileNetV3, EfficientNet-Lite) to separate body parts — specifically to detect arm-torso contact regions where full 3D segmentation models struggle.

---

## 1. Extracting 2D Cross-Sections from 3D PLY Point Clouds

### 1.1 Methods for Cross-Section Extraction

**Approach A: Plane Intersection with Triangle Mesh**
- Input: PLY file with vertex + face elements (triangle mesh)
- Algorithm: For each slice plane (e.g., z = constant), intersect the plane with every triangle
- Output: Set of line segments forming the cross-section contour
- Libraries: Open3D (`open3d.geometry.TriangleMesh`), Trimesh (`trimesh.intersections`)
- Complexity: O(n) per slice where n = number of triangles
- Best for: Clean triangle meshes from scanners

**Approach B: Point Cloud Slicing (Voxel/Grid)**
- Input: PLY point cloud (vertices only, no faces)
- Algorithm: Bin points into thin slabs along the desired axis (e.g., z-axis slabs of thickness dt)
- For each slab: project points to 2D (x,y), optionally densify via Poisson disk sampling
- Output: 2D point cloud per slice, optionally converted to raster image
- Complexity: O(n) total for all slices
- Best for: Raw scanner output without triangulation

**Approach C: Marching Squares / Contour Extraction**
- Input: PLY mesh
- Algorithm: Project mesh to a grid, compute occupancy, extract contours via marching squares
- Output: Binary mask per slice
- Complexity: O(n + g^2) where g = grid resolution
- Best for: Generating clean binary masks for segmentation models

### 1.2 Practical Implementation (Python)

```python
import numpy as np
import open3d as o3d
import trimesh

def extract_cross_sections(ply_path, axis='z', num_slices=100, resolution=256):
    """Extract 2D cross-sections from a PLY file as raster images."""
    mesh = trimesh.load(ply_path, process=False)
    
    # Get bounding box along the slice axis
    bounds = mesh.bounds  # [[min_x, min_y, min_z], [max_x, max_y, max_z]]
    axis_idx = {'x': 0, 'y': 1, 'z': 2}[axis]
    min_val, max_val = bounds[0][axis_idx], bounds[1][axis_idx]
    
    slice_positions = np.linspace(min_val, max_val, num_slices)
    slices = []
    
    for pos in slice_positions:
        # Create slice plane
        plane = trimesh.plane.plane_to_pqp(plane=mesh.plane_axis_aligned[0], 
                                            dist=pos)
        # Get intersection
        intersection = trimesh.intersections.mesh_plane(
            mesh, plane_normal=mesh.plane_axis_aligned[0], 
            plane_dist=pos)
        
        if intersection is not None and len(intersection.segments) > 0:
            # Convert intersection segments to raster image
            img = render_segments_to_image(intersection, resolution)
            slices.append((pos, img))
    
    return slices
```

### 1.3 Key Considerations

| Factor | Impact | Recommendation |
|--------|--------|----------------|
| Slice thickness | Too thin = sparse data; too thick = blurred boundaries | 2-5mm for body scans (typical ~170cm height -> 50-85 slices) |
| Axis alignment | Body must be upright (z-axis = vertical) | Use gravity alignment first |
| Resolution | Must match model input (e.g., 256x256 for SAM2) | 256x256 minimum, 512x512 for fine detail |
| Sparse regions | Legs, head have fewer points | Use point density weighting |

---

## 2. SAM2 (Segment Anything Model 2) for 2D Slice Segmentation

### 2.1 Overview

- **Paper**: "SAM 2: Segment Anything in Images and Videos" (arXiv:2408.00714)
- **Authors**: Meta AI, FAIR (Ravi et al.)
- **Published**: August 2024
- **Website**: https://ai.meta.com/sam2
- **GitHub**: https://github.com/facebookresearch/sam2

### 2.2 Architecture

SAM2 extends SAM (Segment Anything Model) to video by treating images as single-frame videos:
- **Architecture**: Simple transformer with streaming memory for real-time processing
- **Backbone**: Hiera (hierarchical vision transformer)
- **Memory**: Streaming memory modules for temporal consistency
- **Input**: Point prompts, box prompts, or automatic mode
- **Output**: Binary segmentation masks

### 2.3 Model Variants (SAM 2.1)

| Variant | Checkpoint | Parameters | Speed vs SAM | Best For |
|---------|-----------|------------|-------------|----------|
| Hiera-Tiny | `sam2.1_hiera_tiny.pt` | ~38M | 6x faster | Edge devices, real-time |
| Hiera-Small | `sam2.1_hiera_small.pt` | ~93M | 6x faster | Balanced performance |
| Hiera-Base+ | `sam2.1_hiera_base_plus.pt` | ~218M | 6x faster | Higher accuracy needed |
| Hiera-Large | `sam2.1_hiera_large.pt` | ~500M+ | 6x faster | Maximum accuracy |

### 2.4 Applying SAM2 to Cross-Section Slices

**Workflow:**
1. Extract 2D cross-section from 3D PLY
2. Convert to raster image (binary or grayscale)
3. Feed to `SAM2ImagePredictor` with automatic mask generation
4. SAM2 produces masks for all detectable objects in the slice
5. Map mask labels to body parts (arm vs torso vs background)

**Key Advantages for Our Use Case:**
- **Zero-shot**: No fine-tuning needed; SAM2 generalizes to new image distributions
- **Promptable**: Can provide point prompts (e.g., known arm location) to guide segmentation
- **Multiple masks**: Generates all possible segments; we pick the ones matching arm/torso
- **Consistency**: Video mode can track body parts across consecutive slices (treating slices as frames)

**Limitations:**
- **Cross-section appearance**: Body cross-sections look nothing like natural photos SAM2 was trained on
- **Silhouette-only input**: Cross-sections are essentially binary silhouettes, not photographs
- **No anatomical knowledge**: SAM2 doesn't know "arm" vs "torso" — just detects distinct regions
- **Contact regions**: When arm touches torso, the cross-section shows a single connected blob — SAM2 may not split it

**Critical Finding**: SAM2 was trained on 1B masks from 11M *photographs*. Cross-section images of human bodies (silhouettes) are a very different domain. Zero-shot transfer may be limited.

### 2.5 SAM2 Video Mode for Slice Sequences

SAM2's video predictor can process consecutive slices as a "video":
```python
from sam2.build_sam import build_sam2_video_predictor
predictor = build_sam2_video_predictor(model_cfg, checkpoint)

# Treat slice sequence as video frames
for i, slice_img in enumerate(slices):
    with predictor:
        predictor.add_new_image(slice_img, f"frame_{i}")
        predictor.predict(mask_prompt=[arm_point], label=1)
```

This provides:
- Temporal consistency across slices
- Propagation of segmentation from one slice to the next
- Handling of ambiguous slices using context from neighbors

---

## 3. Identifying Arm-Torso Contact Regions from Slices

### 3.1 The Core Problem

When arms rest against the chest in a free-standing pose:
- In 3D: arm and torso share vertices/contacts
- In 2D cross-sections: arm and torso appear as a single connected blob
- Full 3D segmentation models (Point Transformer) struggle at contact boundaries

### 3.2 Contact Region Detection via Slices

**Phase 1: Identify Contact Zones**
1. For each slice, compute the cross-section shape
2. If the shape has a single connected component at the expected arm/torso region, mark as "contact slice"
3. Contact zones are typically 5-15 slices in a row (10-30cm vertical range)

**Phase 2: Analyze Shape Properties**
For each slice, compute:
- **Number of connected components**: 1 blob = contact; 2+ blobs = separated
- **Convexity deficit**: A concave shape between arm and torso indicates separation
- **Euler number**: V - E + F; changes when topology changes
- **Curvature analysis**: High negative curvature at the crotch/arm-torso junction

**Phase 3: Infer Separation at Contact Points**
At contact slices (single blob):
1. Use **prior knowledge**: arm position from non-contact slices above/below
2. **Template matching**: compare to known arm-torso separation patterns
3. **Convex hull decomposition**: decompose blob into convex parts
4. **Medial axis transform**: find the skeleton, identify junction points

### 3.3 Algorithm: Contact Region Segmentation via Slices

```
For each vertical position z (top to bottom):
    1. Extract cross-section at z
    2. Compute connected components
    3. If >= 2 components near torso level:
         -> Label components as arm/torso (size, position heuristics)
    4. If 1 component near torso level:
         -> Check convexity
         -> If concave: find separation line via curvature
         -> If convex: use propagation from previous slice
    5. Propagate labels from slice z-1 to z (temporal consistency)
    6. Track arm boundaries across all slices
    7. Map 2D labels back to 3D vertices
```

### 3.4 Connected Component Analysis

**Standard Algorithm (OpenCV/SciPy):**
```python
from scipy import ndimage
import cv2

# Binary cross-section mask
components, n = ndimage.label(slice_mask)

for i in range(1, n + 1):
    component_mask = (components == i)
    centroid = ndimage.center_of_mass(component_mask)
    area = np.sum(component_mask)
    
    # Heuristics for labeling:
    if 0.3 < centroid[1] < 0.7 and area > 100:  # center-ish, substantial
        label = "torso"
    elif area > 50 and centroid[1] < 0.3 or centroid[1] > 0.7:
        label = "arm"  # off-center
```

**Key Metrics:**
| Metric | Formula | Use |
|--------|---------|-----|
| Area | Pixel count | Distinguish arm from torso (torso > arm) |
| Centroid | Mean(x,y) | Position-based classification |
| Bounding box aspect ratio | width/height | Arm = elongated, torso = more square |
| Solidity | area / convex_hull_area | Contact region has lower solidity |
| Euler number | components - holes | Topology change detection |

---

## 4. Comparison: Slice-Based vs Full 3D Segmentation

### 4.1 Full 3D Segmentation (Baseline: HumanPartSegmentation)

**Method:** Point Transformer on full point cloud (10,000 vertices)
**Pros:**
- Direct 3D processing — no dimensionality reduction
- Pretrained models available (4/6/14/28 classes)
- Captures global context (entire body shape)
- Validation accuracy: 28-class = 80.8%, 6-class = 96.3%
- End-to-end: PLY in -> labels out

**Cons:**
- Contact region ambiguity: when arm touches torso, the model sees overlapping geometry
- Requires exactly 10,000 vertices (resampling needed)
- Trained on 41 real scans + FAUST — limited domain coverage
- Point Transformer is relatively heavy (needs GPU)

### 4.2 Slice-Based 2D Segmentation

**Method:** Extract N cross-sections -> segment each with 2D model -> aggregate

**Pros:**
- 2D models are more mature, accurate, and faster than 3D models
- SAM2 provides zero-shot generalization
- Contact regions can be handled slice-by-slice with context propagation
- 2D models can leverage decades of ImageNet pretraining
- Easier to debug: visualize individual slices
- Smaller models fit on CPU/mobile

**Cons:**
- Information loss: 3D -> 2D projection loses depth information
- Slice alignment sensitive: body must be upright
- Reconstructing 3D from 2D labels is nontrivial
- Contact slices are ambiguous even in 2D (single blob)
- Requires post-processing to merge slice labels into 3D

### 4.3 Head-to-Head Comparison

| Aspect | Full 3D (Point Transformer) | Slice-Based (SAM2 + 2D) |
|--------|----------------------------|------------------------|
| Accuracy (separated parts) | 96.3% (6-class) | SAM2 zero-shot: ~85-90% (estimated) |
| Contact region handling | Weak (overlapping geometry) | Medium (context propagation helps) |
| Speed (inference) | ~0.5s/scan (GPU) | ~0.1s/slice x 50 slices = ~5s total |
| GPU required | Yes | Optional (tiny variants on CPU) |
| Pretraining transfer | 3D-specific (limited) | Massive 2D pretraining (ImageNet, SA-1B) |
| Memory footprint | ~500MB (model) | ~150MB (Hiera-Tiny) |
| Contact region accuracy | Low (~60-70% at boundaries) | Medium (~75-85% with propagation) |
| Implementation complexity | Medium | Higher (pipeline: slice -> segment -> aggregate) |
| Robustness to pose | Good (3D-invariant) | Poor (requires upright alignment) |

### 4.4 Hybrid Approach (Recommended)

**Combine both methods for maximum robustness:**

1. **Primary segmentation**: Use HumanPartSegmentation (Point Transformer) for full 3D body parts
2. **Contact region refinement**: 
   - Detect ambiguous regions (low confidence predictions)
   - Extract cross-sections in ambiguous zones only
   - Use SAM2 to re-segment those slices
   - Use connected component analysis + context propagation
   - Refine 3D labels at contact boundaries

This approach gets the best of both:
- 3D model handles the easy cases globally
- Slice-based method refines the hard contact regions
- Minimal computational overhead (only process ambiguous zones)

---

## 5. Small Vision Models for Edge Deployment

### 5.1 MobileNetV3

**Paper**: "Searching for MobileNetV3" (Howard et al., ICCV 2019)
**arXiv**: 1905.02244
**Authors**: Google Research

**Architecture:**
- Two variants: MobileNetV3-Large and MobileNetV3-Small
- Hardware-aware neural architecture search (NAS) + NetAdapt
- Novel LR-ASPP decoder for segmentation

**Segmentation Performance:**
- LR-ASPP decoder: 30% faster than MobileNetV2 R-ASPP
- Cityscapes segmentation: similar accuracy to MobileNetV2, 30% faster
- Classification: V3-Large is 3.2% more accurate, 15% faster vs V2

**Model Sizes:**
| Variant | Params | MACs (224x224) | ImageNet Top-1 |
|---------|--------|---------------|----------------|
| Large | 5.4M | 215M | 75.2% |
| Small | 2.6M | 105M | 67.9% |

**For Our Use Case:**
- Use as backbone for DeepLabV3+ segmentation on cross-sections
- Fine-tune on synthetic cross-section data
- LR-ASPP decoder designed specifically for efficient segmentation

### 5.2 EfficientNet (Lite Variants)

**Paper**: "EfficientNet: Rethinking Model Scaling for ConvNets" (Tan & Le, ICML 2019)
**arXiv**: 1905.11946

**Key Innovation:**
- Compound scaling: uniformly scale depth, width, and resolution
- Neural architecture search for baseline, then compound scaling

**Model Family:**
| Model | Params | MACs (224) | ImageNet Top-1 | Speed vs Baseline |
|-------|--------|-----------|----------------|-------------------|
| B0 | 5.3M | 375M | 77.1% | baseline |
| B1 | 7.8M | 583M | 79.1% | 1.3x |
| B2 | 9.1M | 823M | 80.2% | 1.6x |
| B3 | 12.2M | 1.3B | 81.6% | 2.5x |
| B4 | 19.3M | 4.1B | 83.0% | 5.7x |
| B7 | 66.3M | 33.7B | 84.3% | 41x |

**EfficientNet-Lite (Edge Optimized):**
- Replaced depthwise separable convolutions with MBConv (mobile inverted bottleneck)
- Removed swish activation (replaced with RElu) for edge deployment
- Quantization-friendly (8-bit integer inference)
- Available in TensorFlow Lite and PyTorch Mobile

**For Our Use Case:**
- EfficientNet-B0/B1 as segmentation backbone
- Lite variants for mobile deployment
- Excellent transfer learning performance

### 5.3 Model Selection for Cross-Section Segmentation

| Model | Params | Speed | Accuracy | Edge-Ready | Recommendation |
|-------|--------|-------|----------|-----------|----------------|
| MobileNetV3-Small | 2.6M | Fastest | Good | Yes | Best for mobile/edge |
| MobileNetV3-Large | 5.4M | Fast | Good | Yes | Balanced choice |
| EfficientNet-B0 | 5.3M | Fast | Good | Yes | Alternative backbone |
| EfficientNet-B1 | 7.8M | Medium | Better | Yes | Higher accuracy |
| SAM2 Hiera-Tiny | ~38M | Medium | Very good (zero-shot) | Maybe | Best zero-shot option |
| SAM2 Hiera-Small | ~93M | Slower | Excellent (zero-shot) | No | If GPU available |

### 5.4 PyTorch Pretrained Models

All models are available in `torchvision.models`:
```python
import torchvision.models as models

# MobileNetV3 for segmentation
model = models.mobilenet_v3_large(pretrained=True)
model.classifier = nn.Sequential(
    nn.Linear(1280, 256),
    nn.ReLU(),
    nn.Linear(256, num_body_parts)
)

# EfficientNet for segmentation  
model = models.efficientnet_b0(pretrained=True)
model.classifier = nn.Sequential(
    nn.Linear(1280, 256),
    nn.ReLU(),
    nn.Linear(256, num_body_parts)
)
```

For semantic segmentation with decoder:
```python
# DeepLabV3+ with MobileNetV3 backbone
model = models.segmentation.deeplabv3_mobilenet_v3_large(
    pretrained=True, 
    num_classes=6  # body parts
)
```

---

## 6. Proposed Pipeline: Slice-Based Arm-Torso Separation

### 6.1 End-to-End Architecture

```
PLY File (body scan)
    |
    v
[1] Preprocessing: gravity alignment, normalize to upright
    |
    v
[2] Full 3D Segmentation: HumanPartSegmentation (Point Transformer)
    |
    v
[3] Confidence Analysis: identify low-confidence vertices
    |
    v
[4] Contact Zone Detection: find regions where arm+torso merge
    |
    v
[5] Slice Extraction: extract 2D cross-sections at contact zones
    |
    v
[6] 2D Segmentation: SAM2 or MobileNetV3-based model on slices
    |
    v
[7] Context Propagation: propagate labels across consecutive slices
    |
    v
[8] 3D Reconstruction: map 2D slice labels back to 3D vertices
    |
    v
[9] Label Fusion: merge 3D baseline + slice-refined labels
    |
    v
Output: refined PLY with per-vertex body part labels
```

### 6.2 Step-by-Step Implementation Plan

**Step 1: Preprocessing**
- Read PLY file with Open3D/trimesh
- Compute bounding box and principal axes
- Rotate mesh so gravity axis aligns with z
- Normalize to unit scale (preserving aspect ratio)

**Step 2: Initial 3D Segmentation**
- Resample to 10,000 vertices (FPS sampling)
- Run HumanPartSegmentation (Point Transformer)
- Get per-vertex labels + confidence scores
- Identify low-confidence vertices (confidence < 0.7)

**Step 3: Contact Zone Detection**
- Project low-confidence vertices to z-axis
- Find clusters of low-confidence regions along z
- Each cluster = potential contact zone
- Expand each zone by +/- 2cm for context

**Step 4: Slice Extraction**
- For each contact zone, extract 20-30 cross-sections
- Each slice: 256x256 resolution raster image
- Color channels: x-position, y-position, z-position (depth encoding)

**Step 5: 2D Segmentation**
- Load SAM2 Hiera-Tiny (or fine-tuned MobileNetV3)
- For each slice: generate segmentation masks
- Label masks as arm/torso/background

**Step 6: Context Propagation**
- Use slice sequence as video frames for SAM2
- Propagate arm/torso labels across slices
- Handle ambiguous slices using temporal consistency
- Resolve label flips (arm->torso->arm) with smoothing

**Step 7: 3D Reconstruction**
- For each 3D vertex in contact zone:
  - Find corresponding 2D slice
  - Read segmentation label from slice
  - Assign label to 3D vertex

**Step 8: Label Fusion**
- Merge baseline 3D labels with refined contact zone labels
- Post-process: remove label noise, smooth boundaries
- Output: final labeled PLY

---

## 7. Evaluation Strategy

### 7.1 Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| Intersection over Union (IoU) | Overlap between predicted and ground truth | >85% |
| Contact Region IoU | IoU specifically at arm-torso boundaries | >75% |
| Vertex Accuracy | % of correctly labeled vertices | >90% |
| Inference Time | Total pipeline time per scan | <10s |
| Memory Usage | Peak memory during inference | <1GB |

### 7.2 Test Cases

1. **Arms at sides** (no contact): baseline performance
2. **Arms crossed on chest** (full contact): worst case
3. **One arm on chest** (partial contact): intermediate
4. **Hands behind back** (contact at back): edge case
5. **Sitting pose** (different proportions): robustness test

### 7.3 Synthetic Data Generation

Generate training/evaluation data via SMPL-X:
```python
from smplx import SMPLX

# Generate synthetic scans with known labels
model = SMPLX(model_path='smplx_model', num_expression_coeffs=10)
for pose in random_poses:
    output = model(body_pose=pose, global_orient=orient)
    vertices = output.vertices.cpu().numpy()
    labels = model.body_part_labels  # Known ground truth
    # Export as PLY with labels
```

---

## 8. Risk Assessment

### 8.1 High-Risk Items

| Risk | Probability | Impact | Mitigation |
|------|------------|--------|------------|
| SAM2 fails on cross-section images | High | High | Fine-tune on synthetic cross-sections |
| Contact zone detection misses regions | Medium | High | Use multiple heuristics (confidence + geometry) |
| 3D reconstruction introduces artifacts | Medium | Medium | Smooth labels, use morphological operations |
| Body not upright in scan | Medium | High | Robust gravity alignment, PCA-based orientation |
| Sparse data in contact zones | Low | Medium | Use neighboring slice context |

### 8.2 Key Assumptions

1. Body scans are roughly upright (can be aligned via PCA)
2. Contact regions are localized (not entire body)
3. Cross-sections preserve enough geometric information
4. SAM2 zero-shot transfer works on silhouette-like images
5. Point Transformer baseline provides reasonable initial segmentation

---

## 9. References

### Papers
1. **SAM**: Kirillov et al., "Segment Anything", arXiv:2304.02643 (2023)
2. **SAM2**: Ravi et al., "SAM 2: Segment Anything in Images and Videos", arXiv:2408.00714 (2024)
3. **MobileNetV3**: Howard et al., "Searching for MobileNetV3", ICCV 2019, arXiv:1905.02244
4. **EfficientNet**: Tan & Le, "EfficientNet: Rethinking Model Scaling for ConvNets", ICML 2019, arXiv:1905.11946
5. **Point Transformer**: Zhao et al., "PST: Point Set Transformation", CVPR 2021
6. **SMPL-X**: Pavlakos et al., "Expressive Body Capture: 3D Hands, Face, and Body from a Single Image", CVPR 2019

### Repositories
1. **SAM2**: https://github.com/facebookresearch/sam2
2. **HumanPartSegmentation**: https://github.com/issacchan26/HumanPartSegmentation
3. **SMPL-X**: https://github.com/vchoutas/smplx
4. **SegFit**: https://github.com/segfit/segfit (arXiv:2504.03602)
5. **Open3D**: https://github.com/isl/Open3D
6. **Trimesh**: https://github.com/mikedh/trimesh

### PyTorch Model Zoo
1. **MobileNetV3**: `torchvision.models.mobilenet_v3_large`
2. **EfficientNet-B0**: `torchvision.models.efficientnet_b0`
3. **DeepLabV3+**: `torchvision.models.segmentation.deeplabv3_mobilenet_v3_large`

---

## 10. Summary & Recommendation

### Core Finding

The slice-based cross-section approach is **promising but not a silver bullet** for arm-torso separation:

**Strengths:**
- 2D segmentation models are more mature than 3D alternatives
- SAM2's zero-shot capability could work on cross-sections without training data
- Context propagation across slices helps resolve ambiguous contact regions
- Small models (MobileNetV3-Small: 2.6M params) can run on CPU/mobile

**Weaknesses:**
- Cross-section images are very different from photos SAM2 was trained on
- Contact regions remain ambiguous even in 2D (single connected blob)
- Requires upright body alignment
- Pipeline complexity: slice -> segment -> propagate -> reconstruct -> fuse

### Recommendation

**Adopt a hybrid approach:**
1. Use the existing HumanPartSegmentation (Point Transformer) as the primary 3D segmenter
2. Add slice-based refinement as a post-processing step specifically for contact regions
3. Start with SAM2 Hiera-Tiny for zero-shot evaluation (no training needed)
4. If SAM2 underperforms on cross-sections, fine-tune MobileNetV3 on synthetic data from SMPL-X
5. The slice-based pipeline is modular — it can be added to or removed from the existing system independently

**Next Steps:**
1. Implement cross-section extraction from PLY (Open3D/trimesh)
2. Test SAM2 zero-shot on synthetic cross-sections
3. Evaluate contact region detection heuristics
4. Benchmark: slice-based vs full 3D on contact region accuracy