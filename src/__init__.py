"""
3D Body Scan Analysis Tool
==========================
A suite for analyzing 3D body scans from PLY files:
- Mirror reflection and symmetry analysis
- ICP alignment of original/mirrored scans
- Body part segmentation (head, shoulders, upper_arm, forearm, thigh, shin, pelvis, chest)
"""

__version__ = "0.1.0"
__all__ = ["io", "mirror", "alignment", "segmentation", "visualization"]
