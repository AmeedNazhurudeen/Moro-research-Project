"""
====================================================================
 P20 Plant Segmentation
 Script 01 — Load & Visualise
====================================================================
 PURPOSE:
   Quick sanity-check before running any segmentation.
   Run this FIRST every time you start a new session.

 USAGE:
   python scripts/01_load_visualize.py

 OUTPUT:
   - Prints cloud statistics to console
   - Opens 3D interactive Open3D window
   - Saves 2 PNG plots to output/
====================================================================
"""

import open3d as o3d
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from pathlib import Path
import sys

# ─── CONFIG ───────────────────────────────────────────────────────
PLY_FILE    = Path(r"C:\Users\ameed\Downloads\P20_PlantSegmentation\data\test_1_pc_downsampled_outlier_removal.ply")
OUTPUT_DIR  = Path(r"C:\Users\ameed\Downloads\P20_PlantSegmentation\output")
# ──────────────────────────────────────────────────────────────────


def check_file(path: Path) -> None:
    if not path.exists():
        print(f"\n❌  ERROR: File not found:\n    {path}")
        print("\n    → Download the .ply file from Google Drive")
        print("    → Place it inside:  data/")
        sys.exit(1)
    size_mb = path.stat().st_size / 1e6
    print(f"\n✅  File found: {path.name}  ({size_mb:.1f} MB)")


def load_cloud(path: Path) -> tuple[o3d.geometry.PointCloud, np.ndarray]:
    print("\n[1/4] Loading point cloud ...")
    pcd = o3d.io.read_point_cloud(str(path))
    pts = np.asarray(pcd.points)
    if len(pts) == 0:
        print("❌  Cloud has zero points. Check the file.")
        sys.exit(1)
    print(f"      Points loaded : {len(pts):,}")
    return pcd, pts


def print_stats(pts: np.ndarray) -> float:
    print("\n[2/4] Computing statistics ...")
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]

    print("─" * 52)
    print("  POINT CLOUD SUMMARY")
    print("─" * 52)
    print(f"  Total points  : {len(pts):,}")
    print(f"  X range       : [{x.min():.3f}, {x.max():.3f}]  Δ={x.ptp():.3f} m")
    print(f"  Y range       : [{y.min():.3f}, {y.max():.3f}]  Δ={y.ptp():.3f} m")
    print(f"  Z range       : [{z.min():.3f}, {z.max():.3f}]  Δ={z.ptp():.3f} m")

    # Nearest-neighbour density estimate
    sample_idx = np.random.choice(len(pts), size=min(5000, len(pts)), replace=False)
    sample = pts[sample_idx]
    tree = cKDTree(sample)
    dists, _ = tree.query(sample, k=2)
    nn = dists[:, 1]
    mean_nn = nn.mean()

    print(f"\n  Avg NN distance: {mean_nn*100:.2f} cm")
    print(f"  Suggested DBSCAN eps : {mean_nn*10*100:.1f} cm")
    print(f"  Suggested DBSCAN min_points : 20–50")
    print("─" * 52)
    return mean_nn


def save_plots(pts: np.ndarray, output_dir: Path) -> None:
    print("\n[3/4] Saving plots ...")
    output_dir.mkdir(parents=True, exist_ok=True)
    z = pts[:, 2]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("P20 — Point Cloud Overview", fontsize=13, fontweight="bold")

    # Z histogram
    axes[0].hist(z, bins=100, color="forestgreen", edgecolor="none", alpha=0.8)
    axes[0].axvline(z.mean(), color="red", linestyle="--", label=f"Mean = {z.mean():.2f} m")
    axes[0].set_xlabel("Z height [m]")
    axes[0].set_ylabel("Point count")
    axes[0].set_title("Height Distribution")
    axes[0].legend(fontsize=8)

    # Top-down view
    sc = axes[1].scatter(pts[:, 0], pts[:, 1], c=z, cmap="viridis", s=0.3, alpha=0.5)
    plt.colorbar(sc, ax=axes[1], label="Z [m]")
    axes[1].set_xlabel("X [m]")
    axes[1].set_ylabel("Y [m]")
    axes[1].set_title("Top-Down View (colour = height)")
    axes[1].set_aspect("equal")

    # Density heatmap
    h = axes[2].hist2d(pts[:, 0], pts[:, 1], bins=150, cmap="hot")
    plt.colorbar(h[3], ax=axes[2], label="Points / bin")
    axes[2].set_xlabel("X [m]")
    axes[2].set_ylabel("Y [m]")
    axes[2].set_title("XY Density Heatmap")
    axes[2].set_aspect("equal")

    plt.tight_layout()
    out_path = output_dir / "01_overview.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"      Saved: {out_path}")


def visualize_3d(pcd: o3d.geometry.PointCloud, pts: np.ndarray) -> None:
    print("\n[4/4] Opening 3D viewer ...")
    print("      Controls:")
    print("        Rotate : Left-click drag")
    print("        Pan    : Right-click drag")
    print("        Zoom   : Scroll wheel")
    print("        Reset  : R key")
    print("      → Close the window to exit\n")

    z = pts[:, 2]
    z_norm = (z - z.min()) / (z.ptp() + 1e-9)
    colors = plt.cm.viridis(z_norm)[:, :3]
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # Bounding box
    aabb = pcd.get_axis_aligned_bounding_box()
    aabb.color = (1, 0, 0)

    o3d.visualization.draw_geometries(
        [pcd, aabb],
        window_name="P20 — Load & Visualise (colour = height)",
        width=1280,
        height=720,
    )


def main():
    print("\n" + "=" * 52)
    print("  P20 Plant Segmentation — Script 01: Load & Visualise")
    print("=" * 52)

    check_file(PLY_FILE)
    pcd, pts = load_cloud(PLY_FILE)
    print_stats(pts)
    save_plots(pts, OUTPUT_DIR)
    visualize_3d(pcd, pts)

    print("\n✅  Script 01 complete.")
    print("    → Next: run scripts/02_euclidean_clustering.py\n")


if __name__ == "__main__":
    main()
