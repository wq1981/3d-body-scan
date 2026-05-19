#!/usr/bin/env python3
"""
SegFit — CLI for 3D Body Scan Segmentation, Alignment, and Visualization
========================================================================

Usage examples::

    # Segment a scan (requires BodySeg model checkpoint)
    python main.py --input scan.ply --output segmented.ply --segment

    # Mirror and align the scan
    python main.py --input scan.ply --output aligned.ply --align

    # Visualize segmentation colors
    python main.py --input scan.ply --segment --visualize

    # Full pipeline: segment, align, visualize
    python main.py --input scan.ply --output segmented.ply \\
        --segment --align --visualize

    # Show the color legend
    python main.py --legend

Architecture: architecture.md
Segmentation: HumanPartSegmentation/ (BodySeg model)
Visualization: src/visualization.py

"""

import argparse
import os
import sys

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        prog="segfit",
        description="3D Body Scan Segmentation, Alignment, and Visualization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Path to input PLY scan file (vertex coordinates only).",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Path to output PLY file (for --segment or --align). "
             "Defaults to <input>_segmented.ply or <input>_aligned.ply.",
    )

    # Actions
    actions = parser.add_argument_group("actions")
    actions.add_argument(
        "--segment",
        action="store_true",
        help="Run BodySeg segmentation on the input scan. "
             "Requires --checkpoint pointing to a trained model.",
    )
    actions.add_argument(
        "--align",
        action="store_true",
        help="Mirror the scan across the X axis (left-right symmetry). "
             "Optionally apply a transform matrix.",
    )
    actions.add_argument(
        "--visualize", "-v",
        action="store_true",
        help="Open an interactive 3D viewer (Open3D). "
             "Shows color-coded body parts if --segment is also set.",
    )
    actions.add_argument(
        "--legend",
        action="store_true",
        help="Print the 8-category color legend and exit.",
    )

    # Options
    opts = parser.add_argument_group("options")
    opts.add_argument(
        "--checkpoint", "-c",
        default=None,
        help="Path to BodySeg model checkpoint (for --segment). "
             "Default: HumanPartSegmentation/checkpoints/best_28_class.pt",
    )
    opts.add_argument(
        "--classes",
        type=int,
        choices=[4, 6, 14, 28],
        default=28,
        help="Number of body-part classes for the BodySeg model (default: 28).",
    )
    opts.add_argument(
        "--mirror-axis",
        choices=["x", "y", "z"],
        default="x",
        help="Axis for mirroring (default: x).",
    )
    opts.add_argument(
        "--point-size",
        type=float,
        default=2.0,
        help="Point size in the visualizer (default: 2.0).",
    )
    opts.add_argument(
        "--downsample",
        type=int,
        default=None,
        help="Downsample points using uniform sampling (e.g. --downsample 5000).",
    )

    return parser.parse_args()


def downsample_pcd(vertices, labels, n_points):
    """Uniformly downsample a point cloud, keeping labels aligned."""
    if len(vertices) <= n_points:
        return vertices, labels
    indices = np.linspace(0, len(vertices) - 1, n_points, dtype=np.int64)
    return vertices[indices], labels[indices]


def run_segmentation(vertices, args):
    """Run BodySeg segmentation using the checkpoint model."""
    from src.visualization import (
        map_28_to_8,
        BODY_PART_COLORS_8,
        SIMPLIFIED_PART_NAMES_8,
    )

    checkpoint_path = args.checkpoint or "HumanPartSegmentation/checkpoints/best_28_class.pt"

    if not os.path.isfile(checkpoint_path):
        print(f"ERROR: Checkpoint not found: {checkpoint_path}")
        sys.exit(1)

    try:
        import torch
    except ImportError:
        print("ERROR: PyTorch is required for segmentation. Install with: pip install torch")
        sys.exit(1)

    try:
        from HumanPartSegmentation.model import BodySeg
    except ImportError:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "HumanPartSegmentation"))
        from model import BodySeg

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Build model
    dim_model = [32, 64, 128, 256, 512]
    model = BodySeg(3, args.classes, dim_model=dim_model, k=16).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()
    print(f"Loaded BodySeg model: {checkpoint_path}")
    print(f"Model classes: {args.classes}")

    # Prepare input tensor
    pos = torch.from_numpy(vertices).to(device).float()

    with torch.no_grad():
        out = model(None, pos)
        labels_28 = out.argmax(dim=1).cpu().numpy()

    print(f"Segmentation complete: {len(vertices)} points labeled.")
    print(f"Label distribution: {dict(zip(*np.unique(labels_28, return_counts=True)))}")

    # Map to 8 categories for visualization
    labels_8 = map_28_to_8(labels_28)
    print(f"\nSimplified to 8 categories:")
    unique, counts = np.unique(labels_8, return_counts=True)
    from src.visualization import LABEL_TO_NAME_8
    for lbl, cnt in zip(unique, counts):
        name = LABEL_TO_NAME_8.get(int(lbl), f"unknown_{lbl}")
        print(f"  {name:12s}: {cnt} points")

    return labels_8, labels_28


def main():
    args = parse_args()

    # Handle --legend
    if args.legend:
        from src.visualization import BodyPartVisualizer
        print(BodyPartVisualizer.get_legend())
        return

    # Validate input
    if not os.path.isfile(args.input):
        print(f"ERROR: Input file not found: {args.input}")
        sys.exit(1)

    # Determine output path
    if not args.output:
        base = os.path.splitext(args.input)[0]
        if args.segment:
            args.output = f"{base}_segmented.ply"
        elif args.align:
            args.output = f"{base}_aligned.ply"
        else:
            args.output = f"{base}_output.ply"

    # Load scan
    print(f"Loading scan: {args.input}")
    from src.visualization import load_ply, export_segmented_ply, mirror_point_cloud

    vertices, _ = load_ply(args.input)
    print(f"  Points: {len(vertices)}")
    print(f"  BBox: [{vertices.min(axis=0)}, {vertices.max(axis=0)}]")

    # Downsample if requested
    if args.downsample:
        print(f"  Downsampled to {args.downsample} points")
        vertices = vertices[::max(1, len(vertices) // args.downsample)]

    labels = None

    # --- Segmentation ---
    if args.segment:
        print("\n--- Segmentation ---")
        labels_8, labels_28 = run_segmentation(vertices, args)
        labels = labels_8
        export_segmented_ply(vertices, labels, args.output, num_classes=8)
        print(f"\nExported segmented PLY: {args.output}")

    # --- Alignment (mirror) ---
    mirrored = None
    transform = np.eye(4, dtype=np.float64)
    if args.align:
        print("\n--- Alignment ---")
        mirrored = mirror_point_cloud(vertices, axis=args.mirror_axis)
        print(f"Mirrored across {args.mirror_axis} axis: {len(mirrored)} points")

        # Export mirrored
        if not args.segment:
            # Without segmentation, just export gray
            from src.visualization import export_segmented_ply
            dummy_labels = np.zeros(len(mirrored), dtype=np.int64)
            export_segmented_ply(mirrored, dummy_labels, args.output, num_classes=8)
        else:
            export_segmented_ply(mirrored, labels, args.output, num_classes=8)
        print(f"Exported aligned PLY: {args.output}")

    # --- Visualization ---
    if args.visualize:
        print("\n--- Visualization ---")
        from src.visualization import (
            BodyPartVisualizer,
            visualize_scan,
            visualize_aligned,
        )

        viz = BodyPartVisualizer(num_classes=8)

        if args.segment and labels is not None:
            if args.align and mirrored is not None:
                # Show alignment comparison
                print("Opening alignment comparison viewer (Original | Mirrored | Transformed)...")
                vis = viz.show_aligned(
                    original=vertices,
                    mirrored=mirrored,
                    transform=transform,
                    labels=labels,
                    point_size=args.point_size,
                )
            else:
                # Show segmentation
                print("Opening segmentation viewer...")
                vis = viz.show_segmented(
                    vertices=vertices,
                    labels=labels,
                    point_size=args.point_size,
                    title=f"Segmentation: {os.path.basename(args.input)}",
                )

            # Print legend to console
            print("\n" + BodyPartVisualizer.get_legend())
            print("\nControls: left-click rotate, right-click pan, scroll zoom, Q to quit.")
            vis.run()
            vis.close()

        elif args.align and mirrored is not None:
            # Show alignment without labels
            print("Opening alignment comparison viewer...")
            vis = viz.show_aligned(
                original=vertices,
                mirrored=mirrored,
                transform=transform,
                point_size=args.point_size,
            )
            print("\nControls: left-click rotate, right-click pan, scroll zoom, Q to quit.")
            vis.run()
            vis.close()

        else:
            # Just show the raw scan
            print("Opening raw scan viewer...")
            import open3d as o3d
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(vertices)
            pcd.colors = o3d.utility.Vector3dVector(
                np.tile([0.7, 0.7, 0.7], (len(vertices), 1))
            )
            o3d.visualization.draw_geometries(
                [pcd],
                window_name=f"Raw Scan: {os.path.basename(args.input)}",
                width=1280,
                height=720,
                point_show_normal=False,
                mesh_show_wireframe=False,
                mesh_show_back_face=False,
            )


if __name__ == "__main__":
    main()
