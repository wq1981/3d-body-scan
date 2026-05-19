# 3D Body Scan Analysis - Research Overview

## Application Requirements
1. PLY file I/O and mirror reflection
2. ICP-based alignment of original + mirrored scans
3. Body part segmentation into: head, shoulders, upper arms, forearms, thighs, shins, pelvis, chest
4. Challenge: free-standing poses with arms touching chest

## Key Research Findings

### 1. HumanPartSegmentation with Point Transformer (PRIMARY CANDIDATE)
- Source: https://github.com/issacchan26/HumanPartSegmentation
- Directly processes PLY files with 10000 vertices
- Pretrained models available for 4/6/14/28 classes
- 28-class labels match our needs exactly
- Validation accuracy: 28-class: 80.8%, 6-class: 96.3%
- Trained on: 41 real human scans + FAUST dataset
- Framework: PyTorch Geometric + Point Transformer

### 2. SegFit + SMPL-X (SECONDARY CANDIDATE)
- Source: https://github.com/segfit/segfit (ETH Zurich, 2025)
- Paper: arXiv:2504.03602
- Hybrid approach: body part segmentation + SMPL-X parametric model fitting
- Handles noise/occlusions: tested on real-world datasets

### 3. SMPL-X Parametric Body Model
- Source: https://github.com/vchoutas/smplx
- Built-in body part labels: each vertex has semantic label
- 14 body part categories matching our needs

### 4. Open3D ICP Registration
- Built into Open3D library
- Point-to-point and Point-to-plane ICP
- RANSAC-based global registration

### 5. Slice-based / Cross-section Approach (User's idea)
- Extract 2D cross-sections from 3D point cloud, segment with 2D model
- SAM2 for 2D slice segmentation

## Recommendation
Start with HumanPartSegmentation as the baseline.
Then evaluate SegFit as enhancement for robustness.
