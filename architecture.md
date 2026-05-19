# Architecture: SegFit — Robust Human Mesh Fitting with Body Part Segmentation

## Overview

SegFit is a hybrid system that combines body-part segmentation with SMPL-X mesh fitting to achieve robust human registration on noisy, cluttered 3D point clouds. The approach assigns body-part labels to individual points, which then guide a two-step SMPL-X fitting: initial pose and orientation estimation using body-part centroids, followed by global refinement of the point cloud alignment.

**Paper**: "Robust Human Registration with Body Part Segmentation on Noisy Point Clouds" (arXiv:2504.03602, 2025)
**Project page**: https://segfit.github.io/

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        SegFit Pipeline                              │
│                                                                     │
│  ┌──────────────┐      ┌──────────────────┐     ┌────────────────┐ │
│  │  Input PLY   │─────►│  Human3D Seg-    │────►│  Body Part     │ │
│  │  Point Cloud │      │  mentation       │     │  Label         │ │
│  │  (raw scan)  │      │  (pretrained)    │     │  Assignment    │ │
│  └──────────────┘      └────────┬─────────┘     └───────┬────────┘ │
│                                 │                        │          │
│                                 ▼                        ▼          │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │                    SMPL-X Fitting                            │  │
│  │                                                              │  │
│  │  ┌────────────────────┐    ┌──────────────────────────┐    │  │
│  │  │ Step 1: Centroid-  │───►│ Step 2: Global           │    │  │
│  │  │ based Pose Init    │    │ Refinement (ICP/L-BFGS)  │    │  │
│  │  │ (body part labels) │    │ (full point cloud)       │    │  │
│  │  └────────────────────┘    └──────────────────────────┘    │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                                 │                                  │
│                                 ▼                                  │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │              Output: Fitted SMPL-X Mesh                      │  │
│  │         (+ refined body-part labels)                         │  │
│  └──────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Core Components

### 1. Segmentation Module (Human3D)

The segmentation module uses the **Human3D** model (ICCV 2023) for 3D multi-human body-part segmentation directly on point clouds.

- **Architecture**: Transformer-based encoder-decoder operating on raw 3D point clouds
- **Training**: Pre-trained on synthetic data (up to 10 humans per scene) + fine-tuned on real Kinect depth data
- **Input**: PLY point clouds (vertex coordinates only, no color needed)
- **Output**: Per-point body-part labels (28 classes)
- **Checkpoint**: Loaded from official Human3D repository (https://github.com/human-3d/Human3D)
- **Key advantage**: Generalizes to out-of-distribution data (e.g., iPhone LiDAR scans) despite being trained on synthetic + Kinect data

### 2. SMPL-X Fitting Module

A two-stage fitting process that leverages body-part segmentation:

**Stage 1: Centroid-based Initialization**
- Compute centroids for each body part from segmented points
- Use body-part centroid positions to estimate initial pose and orientation
- More robust than standard ICP initialization because it ignores background clutter

**Stage 2: Global Refinement**
- Full point cloud alignment using L-BFGS optimization
- Optimizes SMPL-X pose, shape, and global translation/rotation parameters
- Body-part segmentation guides the fitting by weighting human points vs. background

### 3. Alternative Segmentation Approaches

#### BodySeg (HumanPartSegmentation)
A standalone PointTransformer-based model for human body-part segmentation:

- **Architecture**: U-Net style encoder-decoder with PointTransformerConv blocks
- **Framework**: PyTorch Geometric
- **Classes**: Configurable 4/6/14/28 body-part classes
- **Data format**: 10,000 vertices per scan, .txt annotation + .ply input
- **Training accuracy**: Up to 96.5% (4 classes), 80.8% validation (28 classes)
- **Use case**: Fine-grained human mesh parsing (28 parts: head, neck, shoulders, arms, hands, torso, hips, legs, feet)

#### PointTransformerV3
State-of-the-art architecture for general 3D semantic segmentation:

- **Performance**: 77.6% mIoU on ScanNet, 73.6% on S3DIS (Area5)
- **Applicability**: Could replace Human3D backbone for future improvements
- **Source**: Pointcept framework (https://github.com/Pointcept/Pointcept)

---

## Body Part Taxonomy (28 Classes)

| Index | Body Part        | Index | Body Part        |
|-------|------------------|-------|------------------|
| 0     | rest of body     | 14    | left_hand        |
| 1     | head             | 15    | main_body        |
| 2     | neck             | 16    | right_hip        |
| 3     | right_shoulder   | 17    | left_hip         |
| 4     | left_shoulder    | 18    | right_thigh      |
| 5     | right_upper_arm  | 19    | left_thigh       |
| 6     | left_upper_arm   | 20    | right_knee       |
| 7     | right_elbow      | 21    | left_knee        |
| 8     | left_elbow       | 22    | right_leg        |
| 9     | right_fore_arm   | 23    | left_leg         |
| 10    | left_fore_arm    | 24    | right_ankle      |
| 11    | right_wrist      | 25    | left_ankle       |
| 12    | right_hand       | 26    | right_foot       |
| 13    | (reserved)       | 27    | left_foot        |

**Simplified hierarchies**:
- **4 classes**: {main_body, head, arm, leg}
- **6 classes**: {main_body, head, right_arm, left_arm, right_leg, left_leg}
- **14 classes**: Merged left/right variants (shoulder, arm, elbow, forearm, wrist, hand, hip, thigh, knee, leg, ankle, foot + head + rest)

---

## Data Flow

### Input Format
- **PLY files**: Directory of vertex-coordinate-only PLY files
- **SMPL-X ground truth (optional)**: PKL files with corresponding names
  - Multi-human scans: filenames follow `*ply-filename*.pkl` convention

### Running SegFit
```bash
python segfit.py \
  --input_path=<path_to_ply_files> \
  --human3d_ckpt=<path_to_human3d_checkpoint> \
  --is_input_z_up=<True/False> \
  --smplx_gt_dir=<path_to_smplx_ground_truths>
```

### Pipeline Steps (segfit.py)
1. **Inference**: Run Human3D segmentation on input point cloud (`human3d/infer_mhbps.py`)
2. **Prepare SMPL-X GT**: Process ground truth SMPL-X parameters (`src/prepare_smplx_gts.py`)
3. **Fit Model**: Run SMPL-X fitting with segmentation guidance (`src/main.py`)

### Output
- Fitted SMPL-X mesh parameters (pose, shape, translation, rotation)
- Refined body-part labels (improved by mesh feedback loop)
- Results saved to `results/` directory

---

## Environment Setup

### Conda Environments (from segfit.py)
- **human3d_cuda113**: For Human3D segmentation inference
  - Path: `~/miniconda3/envs/human3d_cuda113/bin/python`
- **pytorch3d**: For SMPL-X fitting
  - Path: `~/miniconda3/envs/pytorch3d/bin/python`

### Dependencies (requirements.txt highlights)
- `torch==1.13.1`, `torchvision==0.14.1`, `torchaudio==0.13.1`
- `smplx==0.1.28` — SMPL-X parametric human model
- `open3d==0.18.0` — 3D geometry processing
- `pyrender==0.1.45`, `trimesh==4.3.1` — mesh rendering
- `pytorch3d` (in pytorch3d env) — differentiable rendering
- `numpy==1.23.1`, `scipy==1.13.0`, `scikit-learn==1.4.2`

---

## Datasets

### Evaluation Datasets
- **InterCap**: Motion capture dataset with multi-camera, multi-person captures
- **EgoBody**: Egocentric RGB-D dataset of human-robot interaction scenarios
- **BEHAVE**: Dataset of egocentric human interactions with household objects

### Training Data for Human3D
- **Synthetic data**: Virtual humans in realistic 3D indoor scenes (up to 10 humans)
- **Real data**: Kinect depth data with pseudo-labels
- **Key insight**: Synthetic pre-training prevents overfitting to small real datasets (e.g., EgoBody only has <3 people per scene)

---

## Project Structure

```
/workspace/testowa/2. iniphy/
├── architecture.md                          # This file
├── HumanPartSegmentation/                   # Standalone body-part segmentation
│   ├── model.py                            # BodySeg PointTransformer model
│   ├── dataset.py                          # HumanSeg dataset loader (PYG)
│   ├── test.py                             # Inference + colored PLY output
│   └── README.md                           # Usage documentation
├── SegFit/                                  # Core SegFit system
│   ├── segfit.py                           # Main pipeline orchestrator
│   ├── README.md                           # Usage instructions
│   ├── requirements.txt                    # Python dependencies
│   ├── src/                                # SMPL-X fitting implementation
│   │   ├── main.py                         # Model fitting entry point
│   │   └── prepare_smplx_gts.py            # Ground truth preparation
│   └── human3d/                            # Human3D segmentation (submodule)
│       └── infer_mhbps.py                  # Multi-human body-part segmentation
└── research/                                # Reference papers & documentation
    ├── overview.md                          # Project overview
    ├── segfit.md                            # SegFit paper details
    ├── human_part_pt.md                     # Human Part with Point Transformer
    ├── human3d_dataset.md                   # Human3D dataset/project page
    ├── robust_human_registration.md         # SegFit arXiv paper
    ├── pointtransformerv3.md                # PTv3 model zoo & benchmarks
    ├── smplx_github.md                      # SMPL-X model details
    ├── huggingface_body_seg.md              # HuggingFace body segmentation model
    ├── llm_seg.md                           # LLM-Seg reasoning segmentation
    ├── iccv_human_seg.md                    # Human3D ICCV 2023 paper
    ├── human3d_parsing.md                   # Human3DSEG multi-view parsing
    └── sciencedirect_seg.md                 # ScienceDirect reference
```

---

## Key Design Decisions

1. **Hybrid segmentation + fitting**: Unlike pure ICP-based approaches, SegFit uses body-part labels to initialize and guide the fitting process, making it robust to noise and background clutter.

2. **Two-step fitting**: Centroid-based initialization followed by global refinement avoids local minima that plague single-step ICP approaches.

3. **Bidirectional refinement**: The fitted SMPL-X mesh feeds back to refine body-part labels, creating a mutual improvement loop.

4. **Synthetic pre-training**: Human3D is pre-trained on synthetic data with up to 10 humans per scene, enabling generalization to multi-person scenarios beyond training data limits.

5. **No color requirement**: The system works with vertex-coordinate-only PLY files, making it compatible with LiDAR and depth sensor data.

6. **Coordinate system flexibility**: The `is_input_z_up` parameter handles different coordinate conventions (Z-up vs Y-up), and the `--is_hi4d` flag supports Hi4D dataset alignment.

---

## Performance Benchmarks

### Human3D Segmentation
- Outperforms task-specific SOTA 3D segmentation methods
- Generalizes from synthetic training to real iPhone LiDAR data
- Smooth and robust predictions on Kinect depth video streams

### SegFit Fitting
- Significantly outperforms prior methods on InterCap, EgoBody, and BEHAVE datasets
- Improves both pose estimation accuracy AND segmentation accuracy (mutual benefit)
- Robust to noise and background clutter that breaks standard ICP approaches

### BodySeg Model (standalone)
| Classes | Training Accuracy | Validation Accuracy |
|---------|-------------------|---------------------|
| 4       | 0.965             | 0.953               |
| 6       | 0.970             | 0.963               |
| 14      | 0.902             | 0.869               |
| 28      | 0.866             | 0.808               |

---

## References

1. **SegFit**: Kai Lascheit, Daniel Barath, Marc Pollefeys, Leonidas Guibas, Francis Engelmann. "Robust Human Registration with Body Part Segmentation on Noisy Point Clouds." arXiv:2504.03602, 2025.

2. **Human3D**: Ayc¸a Takmaz, Jonas Schult, Irem Kaftan, Mertcan Akc¸ay, Bastian Leibe, Robert Sumner, Francis Engelmann, Siyu Tang. "3D Segmentation of Humans in Point Clouds with Synthetic Data." ICCV 2023. https://human-3d.github.io/

3. **PointTransformerV3**: Pointcept framework. https://huggingface.co/Pointcept/PointTransformerV3

4. **SMPL-X**: SMPL-X parametric human model. https://github.com/vchoutas/smplx

5. **Human3DParsing**: James Dickens, Kamyar Hamad. "Human3DSEG: Part Segmentation of Human Meshes via Multi-View Human Parsing." arXiv:2507.18655, 2025.
