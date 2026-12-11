import open3d as o3d
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from pathlib import Path
import time
import sys

PLY_FILE = Path(r"C:\Users\ameed\Downloads\P20_PlantSegmentation\data\test_1_pc_downsampled_outlier_removal.ply")
OUTPUT_DIR = Path(r"C:\Users\ameed\Downloads\P20_PlantSegmentation\output\seed_based")
CLOUDCOMPARE_DIR = OUTPUT_DIR / "cloudcompare"

EXPECTED_PLANTS = 3
SEED_GRID = 0.35
SEED_NMS_DIST = 0.28
MAX_ASSIGN_DIST = 0.55
MIN_SIZE = 50

TARGET_PLANT = "largest"

SHOW_OVERVIEW_PLOT = False
SHOW_ALL_3D = True
SHOW_CROPPED_WINDOWS = True


def load_cloud(path):
    if not path.exists():
        print(f"File not found: {path}")
        sys.exit(1)

    pcd_raw = o3d.io.read_point_cloud(str(path))
    pts_raw = np.asarray(pcd_raw.points)

    offset = pts_raw.min(axis=0)
    pts = pts_raw - offset

    print(f"Loaded {len(pts):,} points")
    print(f"Normalized with offset: {offset}")

    return pts, offset


def to_original_coords(points, offset):
    return points + offset


def make_pcd(points, color=None):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    if color is not None:
        pcd.paint_uniform_color(color)
    return pcd


def detect_seed_candidates(pts):
    x = pts[:, 0]
    y = pts[:, 1]

    xi = np.floor((x - x.min()) / SEED_GRID).astype(int)
    yi = np.floor((y - y.min()) / SEED_GRID).astype(int)
    xy_cells = np.column_stack((xi, yi))

    unique_cells, inverse, counts = np.unique(
        xy_cells,
        axis=0,
        return_inverse=True,
        return_counts=True,
    )

    candidates = []

    for cell_idx in range(len(unique_cells)):
        idx = np.flatnonzero(inverse == cell_idx)
        cell_pts = pts[idx]

        if len(cell_pts) < 20:
            continue

        top_point = cell_pts[np.argmax(cell_pts[:, 2])]

        candidates.append({
            "point": top_point,
            "count": len(cell_pts),
            "z": top_point[2],
            "score": top_point[2] * 1000 + len(cell_pts),
        })

    return sorted(candidates, key=lambda d: d["score"], reverse=True)


def select_seeds(candidates):
    seeds = []

    for cand in candidates:
        p = cand["point"]

        if len(seeds) == 0:
            seeds.append(p)
        else:
            d = np.linalg.norm(np.asarray(seeds)[:, :2] - p[:2], axis=1)
            if np.all(d > SEED_NMS_DIST):
                seeds.append(p)

        if len(seeds) == EXPECTED_PLANTS:
            break

    seeds = np.asarray(seeds, dtype=float)

    if len(seeds) < EXPECTED_PLANTS:
        raise RuntimeError(
            f"Only found {len(seeds)} seeds. Try lowering SEED_NMS_DIST or SEED_GRID."
        )

    seeds = seeds[np.argsort(seeds[:, 1])]

    print(f"Seeds kept: {len(seeds)}")
    for i, s in enumerate(seeds):
        print(f"Seed {i}: x={s[0]:.3f}, y={s[1]:.3f}, z={s[2]:.3f}")

    return seeds


def assign_points_to_nearest_seed(pts, seeds):
    seed_xy_tree = cKDTree(seeds[:, :2])
    dist_to_seed, nearest_seed = seed_xy_tree.query(pts[:, :2], k=1)

    labels = nearest_seed.astype(int)
    labels[dist_to_seed > MAX_ASSIGN_DIST] = -1

    return labels


def clean_labels(labels):
    for lbl in sorted(set(labels) - {-1}):
        if np.count_nonzero(labels == lbl) < MIN_SIZE:
            labels[labels == lbl] = -1

    valid = sorted(set(labels) - {-1})
    remap = {old: new for new, old in enumerate(valid)}
    remap[-1] = -1

    return np.asarray([remap[lbl] for lbl in labels], dtype=int)


def build_stats(pts, labels):
    rows = []

    for lbl in sorted(set(labels) - {-1}):
        mask = labels == lbl
        cp = pts[mask]

        rows.append({
            "cluster_id": lbl,
            "points": int(mask.sum()),
            "x_ctr": cp[:, 0].mean(),
            "y_ctr": cp[:, 1].mean(),
            "z_ctr": cp[:, 2].mean(),
            "height_m": np.ptp(cp[:, 2]),
            "x_span_m": np.ptp(cp[:, 0]),
            "y_span_m": np.ptp(cp[:, 1]),
            "z_max": cp[:, 2].max(),
        })

    return pd.DataFrame(rows)


def choose_single_plant(df):
    if TARGET_PLANT == "largest":
        return int(df.loc[df["points"].idxmax(), "cluster_id"])

    if TARGET_PLANT == "tallest":
        return int(df.loc[df["height_m"].idxmax(), "cluster_id"])

    return int(TARGET_PLANT)


def make_colored_cloud(points, labels):
    n_clusters = labels.max() + 1 if labels.max() >= 0 else 0
    cmap = plt.get_cmap("tab20", max(n_clusters, 1))

    colors = np.full((len(points), 3), 0.2)

    for lbl in range(n_clusters):
        colors[labels == lbl] = cmap(lbl % 20)[:3]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    return pcd, cmap


def save_outputs(pts, labels, seeds, df, selected_cluster, offset):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CLOUDCOMPARE_DIR.mkdir(parents=True, exist_ok=True)

    pts_original = to_original_coords(pts, offset)

    pcd_all_local, cmap = make_colored_cloud(pts, labels)
    pcd_all_original, _ = make_colored_cloud(pts_original, labels)

    o3d.io.write_point_cloud(str(OUTPUT_DIR / "03_all_3_plants_clustered_local_view.ply"), pcd_all_local)
    o3d.io.write_point_cloud(str(OUTPUT_DIR / "03_seed_clusters_filled.ply"), pcd_all_original)
    o3d.io.write_point_cloud(str(CLOUDCOMPARE_DIR / "all_3_plants_colored_points.ply"), pcd_all_original)

    df.to_csv(OUTPUT_DIR / "03_seed_stats_filled.csv", index=False)
    df.to_csv(CLOUDCOMPARE_DIR / "plant_stats.csv", index=False)

    single_pts_local = pts[labels == selected_cluster]
    single_pts_original = to_original_coords(single_pts_local, offset)

    pcd_single = make_pcd(single_pts_original, color=[0.0, 0.55, 0.15])

    o3d.io.write_point_cloud(
        str(OUTPUT_DIR / f"03_single_plant_cluster_{selected_cluster}.ply"),
        pcd_single,
    )

    o3d.io.write_point_cloud(
        str(CLOUDCOMPARE_DIR / f"selected_plant_{selected_cluster}_points.ply"),
        pcd_single,
    )

    cropped_clouds = []

    n_clusters = labels.max() + 1 if labels.max() >= 0 else 0

    for lbl in range(n_clusters):
        plant_pts_local = pts[labels == lbl]
        plant_pts_original = to_original_coords(plant_pts_local, offset)
        color = cmap(lbl % 20)[:3]

        plant_pcd_local = make_pcd(plant_pts_local, color=color)
        plant_pcd_original = make_pcd(plant_pts_original, color=color)

        local_out = OUTPUT_DIR / f"03_crop_plant_{lbl}_local.ply"
        cc_out = CLOUDCOMPARE_DIR / f"plant_{lbl}_points.ply"

        o3d.io.write_point_cloud(str(local_out), plant_pcd_local)
        o3d.io.write_point_cloud(str(cc_out), plant_pcd_original)

        cropped_clouds.append((lbl, plant_pcd_local, cc_out))

    seed_pcd = make_pcd(to_original_coords(seeds, offset), color=[1.0, 0.0, 0.0])
    o3d.io.write_point_cloud(str(CLOUDCOMPARE_DIR / "seed_points.ply"), seed_pcd)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f"Seed-Based Filled - {n_clusters} plants | selected={selected_cluster}",
        fontsize=12,
        fontweight="bold",
    )

    for lbl in range(n_clusters):
        mask = labels == lbl
        axes[0].scatter(
            pts[mask, 0],
            pts[mask, 1],
            c=[cmap(lbl % 20)[:3]],
            s=2,
            alpha=0.8,
        )

    if np.any(labels == -1):
        axes[0].scatter(
            pts[labels == -1, 0],
            pts[labels == -1, 1],
            c="#222222",
            s=0.5,
            alpha=0.2,
        )

    axes[0].scatter(
        seeds[:, 0],
        seeds[:, 1],
        c="red",
        s=45,
        marker="x",
        label="Seeds",
        zorder=5,
    )

    axes[0].set_title("Top-down separated plants")
    axes[0].set_aspect("equal")
    axes[0].legend()
    axes[0].set_xlabel("X [m]")
    axes[0].set_ylabel("Y [m]")

    axes[1].barh(
        df["cluster_id"],
        df["points"],
        color="steelblue",
        alpha=0.85,
    )

    axes[1].set_title("Points per plant")
    axes[1].set_xlabel("Point count")
    axes[1].set_ylabel("Cluster ID")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "03_seed_filled_overview.png", dpi=150, bbox_inches="tight")

    if SHOW_OVERVIEW_PLOT:
        plt.show()
    else:
        plt.close(fig)

    print("\nSaved point clouds:")
    print(OUTPUT_DIR / "03_all_3_plants_clustered_local_view.ply")
    print(CLOUDCOMPARE_DIR / "all_3_plants_colored_points.ply")
    for lbl, _, cc_out in cropped_clouds:
        print(cc_out)

    if SHOW_ALL_3D:
        print("\nOpening all 3 clustered plants in one 3D window...")

        geoms = [pcd_all_local]

        for seed in seeds:
            sp = o3d.geometry.TriangleMesh.create_sphere(radius=0.025)
            sp.translate(seed)
            sp.paint_uniform_color([1, 0, 0])
            geoms.append(sp)

        o3d.visualization.draw_geometries(
            geoms,
            window_name="All 3 Plants - Clustered",
            width=1280,
            height=720,
        )

    if SHOW_CROPPED_WINDOWS:
        for lbl, plant_pcd_local, cc_out in cropped_clouds:
            print(f"\nOpening cropped plant {lbl}")
            print(f"CloudCompare file: {cc_out}")

            o3d.visualization.draw_geometries(
                [plant_pcd_local],
                window_name=f"Cropped Plant {lbl}",
                width=900,
                height=700,
            )


def main():
    print("Seed-based plant separation and CloudCompare export")
    print(f"Expected plants: {EXPECTED_PLANTS}")

    t0 = time.time()

    pts, offset = load_cloud(PLY_FILE)

    candidates = detect_seed_candidates(pts)
    seeds = select_seeds(candidates)

    labels = assign_points_to_nearest_seed(pts, seeds)
    labels = clean_labels(labels)

    n_clusters = labels.max() + 1 if labels.max() >= 0 else 0

    print(f"\nClusters kept : {n_clusters}")
    print(f"Noise points  : {np.count_nonzero(labels == -1):,}")

    if n_clusters == 0:
        raise RuntimeError("No clusters found.")

    if n_clusters != EXPECTED_PLANTS:
        print(f"Warning: expected {EXPECTED_PLANTS} plants, but got {n_clusters} clusters.")

    df = build_stats(pts, labels)

    print("\nCluster stats:")
    print(df.to_string(index=False))

    selected_cluster = choose_single_plant(df)
    print(f"\nSelected plant: cluster {selected_cluster}")

    save_outputs(pts, labels, seeds, df, selected_cluster, offset)

    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()