"""
====================================================================
 P20 Plant Segmentation
 Script 02 — Euclidean Distance-Based Plant Segmentation (DBSCAN)
====================================================================
 PURPOSE:
   Segments individual maize plants from the pre-processed point
   cloud using DBSCAN (Density-Based Spatial Clustering).

   DBSCAN groups points that are close together in 3D space.
   Each cluster = one plant (ideally).

 HOW IT WORKS:
   1. Load the ground-removed, downsampled .ply file
   2. Optional: voxel downsample for speed
   3. Run DBSCAN clustering
   4. Filter clusters by size (remove tiny noise clusters)
   5. Assign a unique colour to each plant cluster
   6. Save results as a coloured .ply file
   7. Print per-cluster statistics
   8. Visualise interactively

 TUNE THESE PARAMETERS (Cell: CONFIG):
   EPS        — Search radius in metres. Start: 0.10 m
                Too small → plants split into pieces
                Too large → plants merged together
   MIN_POINTS — Min points to form a cluster. Start: 30
                Too small → noise becomes a cluster
                Too large → small plants ignored
   MIN_CLUSTER_SIZE — Discard clusters smaller than this.
                      Removes stray noise clusters.

 USAGE:
   python scripts/02_euclidean_clustering.py

 OUTPUT:
   output/euclidean/02_clusters_coloured.ply   — coloured result
   output/euclidean/02_cluster_stats.csv       — per-cluster table
   output/euclidean/02_cluster_overview.png    — 2D overview plot
====================================================================
"""

import open3d as o3d
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.cluster import DBSCAN
from pathlib import Path
from tqdm import tqdm
import time
import sys

# ─── CONFIG — TUNE THESE ──────────────────────────────────────────
PLY_FILE         = Path(r"C:\Users\ameed\Downloads\P20_PlantSegmentation\data\test_1_pc_downsampled_outlier_removal.ply")
OUTPUT_DIR       = Path(r"C:\Users\ameed\Downloads\P20_PlantSegmentation\output\euclidean")

EPS              = 0.0025    # metres — search radius for DBSCAN
MIN_POINTS       = 10      # minimum points to form a cluster
MIN_CLUSTER_SIZE = 30     # discard clusters with fewer than this many points
VOXEL_SIZE       = None    # e.g. 0.02 to speed up large clouds; None = skip
# ──────────────────────────────────────────────────────────────────


def load_cloud(path: Path):
    if not path.exists():
        print(f"\n❌  File not found: {path}")
        print("    Run Script 01 first to verify your file path.")
        sys.exit(1)
    pcd = o3d.io.read_point_cloud(str(path))
    pts = np.asarray(pcd.points)
    print(f"  Loaded {len(pts):,} points from {path.name}")
    return pcd, pts


def optional_downsample(pcd, voxel_size):
    if voxel_size is None:
        return pcd, np.asarray(pcd.points)
    print(f"  Voxel downsampling at {voxel_size*100:.1f} cm ...")
    pcd_ds = pcd.voxel_down_sample(voxel_size)
    pts_ds = np.asarray(pcd_ds.points)
    print(f"  Points after downsampling: {len(pts_ds):,}")
    return pcd_ds, pts_ds


def run_dbscan(pts: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    print(f"\n  Running DBSCAN  (eps={eps} m,  min_samples={min_samples}) ...")
    t0 = time.time()
    db = DBSCAN(eps=eps, min_samples=min_samples, algorithm='ball_tree', n_jobs=-1)
    labels = db.fit_predict(pts)
    elapsed = time.time() - t0

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise    = (labels == -1).sum()
    print(f"  Done in {elapsed:.1f}s")
    print(f"  Raw clusters found : {n_clusters}")
    print(f"  Noise points       : {n_noise:,}  ({100*n_noise/len(pts):.1f}%)")
    return labels


def filter_clusters(labels: np.ndarray, min_size: int):
    """Re-label small clusters as noise (-1)."""
    filtered = labels.copy()
    unique, counts = np.unique(labels, return_counts=True)
    removed = 0
    for lbl, cnt in zip(unique, counts):
        if lbl == -1:
            continue
        if cnt < min_size:
            filtered[filtered == lbl] = -1
            removed += 1

    # Re-index so labels are 0, 1, 2, ...
    valid_labels = sorted(set(filtered) - {-1})
    remap = {old: new for new, old in enumerate(valid_labels)}
    remap[-1] = -1
    final = np.array([remap[l] for l in filtered])

    print(f"\n  After filtering (min_size={min_size}):")
    print(f"    Clusters kept    : {len(valid_labels)}")
    print(f"    Clusters removed : {removed}")
    return final


def build_cluster_stats(pts: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    rows = []
    valid_labels = sorted(set(labels) - {-1})
    for lbl in valid_labels:
        mask = labels == lbl
        cluster_pts = pts[mask]
        x, y, z = cluster_pts[:, 0], cluster_pts[:, 1], cluster_pts[:, 2]
        rows.append({
            "cluster_id"   : lbl,
            "point_count"  : mask.sum(),
            "x_center"     : x.mean(),
            "y_center"     : y.mean(),
            "z_center"     : z.mean(),
            "x_span_m"     : x.ptp(),
            "y_span_m"     : y.ptp(),
            "height_m"     : z.ptp(),
            "z_min"        : z.min(),
            "z_max"        : z.max(),
        })
    df = pd.DataFrame(rows)
    return df


def colour_by_cluster(pcd, pts, labels):
    """Assign unique colours per cluster; noise = dark grey."""
    n_clusters = labels.max() + 1 if labels.max() >= 0 else 0
    cmap = cm.get_cmap("tab20", max(n_clusters, 1))

    colors = np.zeros((len(pts), 3))
    for lbl in range(n_clusters):
        mask = labels == lbl
        colors[mask] = cmap(lbl % 20)[:3]
    # Noise points → dark grey
    noise_mask = labels == -1
    colors[noise_mask] = [0.2, 0.2, 0.2]

    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd


def save_results(pcd, df: pd.DataFrame, output_dir: Path, pts, labels):
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save coloured point cloud
    ply_out = output_dir / "02_clusters_coloured.ply"
    o3d.io.write_point_cloud(str(ply_out), pcd)
    print(f"\n  Saved coloured cloud : {ply_out}")

    # Save CSV stats
    csv_out = output_dir / "02_cluster_stats.csv"
    df.to_csv(csv_out, index=False)
    print(f"  Saved cluster stats  : {csv_out}")

    # Save 2D overview plot
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        f"Euclidean Clustering (DBSCAN) — eps={EPS} m, min_pts={MIN_POINTS}",
        fontsize=12, fontweight="bold"
    )

    n_clusters = labels.max() + 1 if labels.max() >= 0 else 0
    cmap = cm.get_cmap("tab20", max(n_clusters, 1))

    # Top-down coloured view
    for lbl in range(n_clusters):
        mask = labels == lbl
        axes[0].scatter(pts[mask, 0], pts[mask, 1],
                        c=[cmap(lbl % 20)[:3]], s=0.3, alpha=0.6)
    noise_mask = labels == -1
    if noise_mask.any():
        axes[0].scatter(pts[noise_mask, 0], pts[noise_mask, 1],
                        c=["#444444"], s=0.1, alpha=0.3, label="noise")
    axes[0].set_xlabel("X [m]")
    axes[0].set_ylabel("Y [m]")
    axes[0].set_title(f"Top-Down View — {n_clusters} clusters")
    axes[0].set_aspect("equal")

    # Cluster size distribution
    if not df.empty:
        axes[1].bar(df["cluster_id"], df["point_count"], color="steelblue", alpha=0.8)
        axes[1].set_xlabel("Cluster ID")
        axes[1].set_ylabel("Point count")
        axes[1].set_title("Points per Cluster")
        axes[1].axhline(df["point_count"].mean(), color="red", linestyle="--",
                        label=f"Mean = {df['point_count'].mean():.0f}")
        axes[1].legend()

    plt.tight_layout()
    png_out = output_dir / "02_cluster_overview.png"
    plt.savefig(png_out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved overview plot  : {png_out}")


def print_summary(df: pd.DataFrame):
    if df.empty:
        print("\n⚠️   No valid clusters found!")
        print("    → Try DECREASING eps or MIN_CLUSTER_SIZE")
        return

    print("\n" + "─" * 60)
    print("  CLUSTER STATISTICS SUMMARY")
    print("─" * 60)
    print(f"  Total plant clusters : {len(df)}")
    print(f"  Avg points/cluster   : {df['point_count'].mean():.0f}")
    print(f"  Avg height           : {df['height_m'].mean():.3f} m")
    print(f"  Avg XY span (X)      : {df['x_span_m'].mean():.3f} m")
    print(f"  Avg XY span (Y)      : {df['y_span_m'].mean():.3f} m")
    print("─" * 60)
    print("\n  Top 10 clusters by point count:")
    print(df.nlargest(10, "point_count")
          [["cluster_id", "point_count", "height_m", "x_center", "y_center"]]
          .to_string(index=False))


def visualize_3d(pcd):
    print("\n  Opening 3D viewer (each colour = one plant cluster) ...")
    print("  Close window to finish.\n")
    o3d.visualization.draw_geometries(
        [pcd],
        window_name="P20 — Euclidean Clustering (each colour = 1 plant)",
        width=1280,
        height=720,
    )


def main():
    print("\n" + "=" * 60)
    print("  P20 Plant Segmentation — Script 02: Euclidean Clustering")
    print("=" * 60)
    print(f"\n  Parameters:")
    print(f"    EPS              = {EPS} m")
    print(f"    MIN_POINTS       = {MIN_POINTS}")
    print(f"    MIN_CLUSTER_SIZE = {MIN_CLUSTER_SIZE}")
    print(f"    VOXEL_SIZE       = {VOXEL_SIZE}")

    pcd, pts = load_cloud(PLY_FILE)
    pcd, pts = optional_downsample(pcd, VOXEL_SIZE)

    labels = run_dbscan(pts, EPS, MIN_POINTS)
    labels = filter_clusters(labels, MIN_CLUSTER_SIZE)

    df = build_cluster_stats(pts, labels)
    pcd = colour_by_cluster(pcd, pts, labels)

    save_results(pcd, df, OUTPUT_DIR, pts, labels)
    print_summary(df)

    visualize_3d(pcd)

    print("\n✅  Script 02 complete.")
    print(f"    Results in: {OUTPUT_DIR}")
    print("    → Next: run scripts/03_seed_based_segmentation.py\n")


if __name__ == "__main__":
    main()
