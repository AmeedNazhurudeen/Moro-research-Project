#!/usr/bin/env python3
"""
Biologically meaningful plant skeleton extraction from a single-plant point cloud.

Pipeline (11 steps)
-------------------
 1. Preprocess (SOR, ROR, voxel downsample)
 2. Stem / leaf segmentation (multi-scale PCA, weighted scoring, region growing)
 3. k-NN graph (NetworkX)
 4. Stem centerline (Laplacian contraction + Z-slice ordering)
 5. Leaf cluster detection (adaptive DBSCAN + angular split for nearby leaves)
 6. Stem–leaf junction detection
 7. Leaf midrib skeleton (geodesic shortest path)
 8. Skeleton smoothing (Savitzky–Golay)
 9. Final tree graph (NetworkX)
10. Per-leaf measurements (CSV export)
    - Insertion height: Z-coordinate of each stem–leaf junction (m)
    - Leaf angle: angle between junction→tip direction and vertical (deg)
    - Per-leaf length: geodesic midrib path length (m)
11. Interactive PyVista viewer (per-leaf colors + numbered labels)

Install
-------
    pip install open3d numpy scipy scikit-learn networkx pyvista laspy

Example
-------
    python leaf_length.py
    python leaf_length.py --input ../P147/P147_Segmented/plant.las --output_dir skeleton_output
    # Tune nearby-leaf separation if needed:
    python ML_Plant_Structure.py --dbscan_eps_voxel_factor 5.0 --leaf_split_min_angle_deg 30
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import subprocess
import shutil
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Any

import laspy
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3d projection)
import networkx as nx
import numpy as np
import open3d as o3d
import pyvista as pv
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors, kneighbors_graph

DEFAULT_BIN = (
    Path(__file__).resolve().parent
    / "P147"
    / "230621pc_kinematic_calibration"
    / "LtR_10th_Plant_230621pc_kinematic_calibration.bin"
)

CLOUDCOMPARE_EXE = Path(r"C:\Program Files\CloudCompare\CloudCompare.exe")

CLASS_COLORS = {
    0: (0.15, 0.72, 0.22),
    1: (0.92, 0.18, 0.18),
    2: (0.15, 0.42, 0.95),
    3: (0.95, 0.62, 0.08),
    4: (0.62, 0.18, 0.82),
    5: (0.08, 0.78, 0.72),
    6: (0.90, 0.38, 0.62),
    7: (0.82, 0.82, 0.12),
    8: (0.48, 0.32, 0.12),
}
UNMATCHED_COLOR = (0.55, 0.55, 0.55)


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class PipelineConfig:
    """All tunable pipeline parameters."""

    # Step 1 – preprocessing
    sor_neighbors: int = 20
    sor_std_ratio: float = 2.0
    ror_radius: float = 0.012
    ror_min_neighbors: int = 8
    voxel_size: float = 0.004
    normal_radius: float = 0.012
    normal_radius_factor: float = 3.0
    use_adaptive_normal_radius: bool = True
    normal_max_nn: int = 40

    # Step 2 – segmentation (geometry)
    feature_k: int = 48
    feature_scales: tuple[int, ...] = (20, 40, 80)
    stem_radial_max: float = 0.0345
    stem_radial_cap_factor: float = 1.5
    stem_radial_floor_factor: float = 0.85 #changed from 0.85 to 0.80
    use_adaptive_stem_radius: bool = True
    adaptive_stem_radius_sigma: float = 1.0
    stem_verticality_min: float = 0.55
    stem_linearity_min: float = 0.35
    stem_curvature_max: float = 0.25
    leaf_planarity_min: float = 0.18
    root_xy_cell: float = 0.01
    root_density_z_frac: float = 0.55

    # Step 2 – weighted stem scoring (replaces hard AND thresholds)
    stem_score_weight_radial: float = 0.40
    stem_score_weight_linearity: float = 0.30
    stem_score_weight_curvature: float = 0.20
    stem_score_weight_verticality: float = 0.10
    stem_score_threshold: float = 0.58

    # Step 2 – region-growing stem refinement
    use_region_growing: bool = True
    stem_seed_linearity_min: float = 0.60
    stem_seed_curvature_max: float = 0.12
    stem_seed_radial_frac: float = 0.55
    region_grow_k: int = 16
    region_grow_normal_sim_min: float = 0.75
    region_grow_curvature_sim: float = 0.08
    region_grow_linearity_sim: float = 0.15
    region_grow_radial_sim: float = 0.012

    # Step 2 – post-segmentation leaf cleanup
    min_leaf_component_size: int = 50
    leaf_component_graph_k: int = 12

    # Step 3 – graph
    graph_k: int = 12
    graph_max_edge: float = 0.07

    # Step 4 – stem centerline
    laplacian_k: int = 16
    laplacian_iterations: int = 35
    laplacian_contract: float = 0.55
    laplacian_volume: float = 0.12
    stem_z_step: float = 0.008
    stem_smooth_window: int = 5

    # Step 5 – leaf clusters (adaptive DBSCAN + angular split for nearby leaves)
    leaf_cluster_eps: float = 0.028
    leaf_cluster_min_points: int = 25
    leaf_max_clusters: int = 20
    use_adaptive_dbscan: bool = True
    dbscan_eps_nn_factor: float = 2.5
    dbscan_eps_voxel_factor: float = 4.0
    dbscan_min_samples_density_factor: float = 0.002
    split_nearby_leaves: bool = True
    leaf_split_min_cluster_size: int = 3000
    leaf_split_min_angle_deg: float = 40.0
    leaf_split_max_k: int = 3

    # Hybrid leaf pipeline: DBSCAN on lower canopy; geodesic only in crown.
    use_geodesic_primary: bool = False
    use_dbscan_leaf_fallback: bool = True
    geodesic_min_junctions: int = 2
    geodesic_max_junctions: int = 8
    junction_z_bin_m: float = 0.032
    junction_z_step_m: float = 0.018
    junction_seed_min_points: int = 20
    # Merge seeds with Δz < 3 cm and Δangle < 12°; drop weak support
    junction_nms_z_m: float = 0.03
    junction_nms_ang_deg: float = 12.0
    junction_min_support: int = 20
    junction_min_support_frac: float = 0.05
    plant_graph_k: int = 12
    plant_graph_max_edge: float = 0.050
    # Crown-only geometric refinements (upper 30% of plant height)
    crown_height_frac: float = 0.30
    crown_graph_height_frac: float = 0.30
    crown_stem_radius_scale: float = 1.55
    crown_stem_z_bins: int = 8
    junction_radial_max: float = 0.045
    junction_density_k: int = 16
    junction_density_radius: float = 0.012
    junction_min_direction_modes: int = 2
    junction_angle_bin_deg: float = 30.0
    crown_graph_k: int = 10
    crown_graph_max_edge: float = 0.035
    crown_bridge_dist_scale: float = 1.15
    crown_bridge_angle_deg: float = 22.0
    crown_bridge_radial_diff: float = 0.012
    crown_angular_jump_deg: float = 28.0
    crown_assign_alpha: float = 1.0
    crown_assign_beta: float = 0.035
    crown_assign_gamma: float = 0.8
    crown_assign_delta: float = 1.2
    crown_geodesic_k: int = 12
    crown_geodesic_max_edge: float = 0.040
    crown_min_seed_points: int = 40
    crown_seed_radial_band: float = 0.055
    use_crown_geodesic_growing: bool = True
    # Absorb tiny crown fragments (prevent unmatched gray clusters)
    crown_fragment_min_points: int = 150
    crown_fragment_min_frac: float = 0.03
    fragment_merge_w_euc: float = 0.45
    fragment_merge_w_ang: float = 0.35
    fragment_merge_w_rad: float = 0.20

    # Step 7 – leaf skeleton (long/drooping leaves need larger graph edges)
    leaf_graph_k: int = 18
    leaf_graph_max_edge: float = 0.075

    # Step 8 – smoothing
    smooth_window: int = 7
    smooth_polyorder: int = 2

    # Output
    output_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent / "skeleton_output"
    )


@dataclass
class PreprocessResult:
    xyz_raw: np.ndarray
    xyz_clean: np.ndarray
    xyz_work: np.ndarray
    normals: np.ndarray
    pcd_clean: o3d.geometry.PointCloud
    pcd_work: o3d.geometry.PointCloud
    rgb_raw: np.ndarray | None = None
    rgb_work: np.ndarray | None = None


@dataclass
class PCAFeatures:
    """Standard geometric PCA descriptors (λ1 ≥ λ2 ≥ λ3)."""

    linearity: np.ndarray
    planarity: np.ndarray
    scattering: np.ndarray
    curvature: np.ndarray
    omnivariance: np.ndarray
    anisotropy: np.ndarray
    eigenentropy: np.ndarray
    surface_variation: np.ndarray


@dataclass
class SegmentationResult:
    stem_mask: np.ndarray
    leaf_mask: np.ndarray
    stem_points: np.ndarray
    leaf_points: np.ndarray
    verticality: np.ndarray
    planarity: np.ndarray
    linearity: np.ndarray
    curvature: np.ndarray
    scattering: np.ndarray
    stem_xy: np.ndarray
    stem_score: np.ndarray | None = None
    radial: np.ndarray | None = None
    verticality_deg: np.ndarray | None = None


@dataclass
class StemSkeletonResult:
    points: np.ndarray
    ordered_indices: list[int]


@dataclass
class LeafClusterResult:
    clusters: list[np.ndarray]
    labels: np.ndarray


@dataclass
class LeafSkeletonResult:
    junctions: np.ndarray
    junction_stem_indices: np.ndarray
    paths: list[np.ndarray]
    tips: np.ndarray
    cluster_indices: list[int]


@dataclass
class PlantSkeletonGraph:
    graph: nx.Graph
    node_positions: np.ndarray
    node_roles: list[str]
    stem_edge_indices: list[tuple[int, int]]
    leaf_edge_indices: list[tuple[int, int]]


@dataclass
class Measurements:
    stem_length_m: float
    leaf_lengths_m: list[float]
    n_leaves: int
    insertion_heights_m: list[float]
    leaf_angles_deg: list[float]
    total_skeleton_length_m: float


@dataclass
class GrowthStageRecord:
    """One plant's structural traits at one growth stage (one scan date)."""

    plant_id: str
    stage_label: str
    stage_date: str
    days_from_first: int
    stem_length_m: float
    n_leaves: int
    total_leaf_length_m: float
    mean_leaf_length_m: float
    max_leaf_length_m: float
    mean_insertion_height_m: float
    mean_leaf_angle_deg: float
    total_skeleton_length_m: float


@dataclass
class GrowthInterval:
    """Growth between two consecutive scan stages for one plant."""

    plant_id: str
    from_date: str
    to_date: str
    days: int
    stem_length_start_m: float
    stem_length_end_m: float
    stem_length_growth_m: float
    n_leaves_start: int
    n_leaves_end: int
    n_leaves_growth: int
    leaf_length_start_m: float
    leaf_length_end_m: float
    leaf_length_growth_m: float


@dataclass
class PipelineResult:
    preprocess: PreprocessResult
    segmentation: SegmentationResult
    plant_graph: nx.Graph
    stem_skeleton: StemSkeletonResult
    leaf_clusters: LeafClusterResult
    leaf_skeleton: LeafSkeletonResult
    smoothed_stem: np.ndarray
    smoothed_leaf_paths: list[np.ndarray]
    skeleton_graph: PlantSkeletonGraph
    measurements: Measurements


# =============================================================================
# Step 1 – Load & preprocess
# =============================================================================


def _resolve_readable_cloud_path(path: Path) -> Path:
    """
    Resolve an input path to a format this pipeline can load.

    CloudCompare ``.bin`` (CCB2) cannot be read by laspy/Open3D. If the user
    points at such a file, fall back to a matching ``.las`` when available.
    """
    path = Path(path)
    if path.suffix.lower() != ".bin":
        return path
    if not path.is_file():
        return path
    head = path.read_bytes()[:4]
    if head != b"CCB2":
        return path

    candidates = [
        path.with_suffix(".las"),
        path.parent / f"{path.stem}.las",
        path.parent.parent
        / "old segmented_files"
        / f"{path.stem}.las",
        Path(__file__).resolve().parent
        / "P147"
        / "230621pc_kinematic_calibration"
        / "old segmented_files"
        / f"{path.stem}.las",
    ]
    for cand in candidates:
        if cand.is_file():
            print(
                f"    Note: CloudCompare .bin is not readable in Python; "
                f"using LAS instead:\n      {cand}"
            )
            return cand
    raise ValueError(
        f"CloudCompare .bin file cannot be loaded directly: {path}\n"
        "Export the cloud to .las/.ply in CloudCompare, or place a matching "
        f"{path.stem}.las next to the .bin / in old segmented_files."
    )


def load_point_cloud(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Load PLY / PCD / LAS / LAZ (and resolve CloudCompare .bin → LAS), centre at origin."""
    path = _resolve_readable_cloud_path(Path(path))
    suffix = path.suffix.lower()
    rgb: np.ndarray | None = None
    if suffix in {".las", ".laz"}:
        las = laspy.read(str(path))
        xyz = np.column_stack(
            (np.asarray(las.x), np.asarray(las.y), np.asarray(las.z))
        ).astype(np.float64)
        if hasattr(las, "red") and hasattr(las, "green") and hasattr(las, "blue"):
            rgb = np.column_stack(
                (
                    np.asarray(las.red, dtype=np.float64),
                    np.asarray(las.green, dtype=np.float64),
                    np.asarray(las.blue, dtype=np.float64),
                )
            )
            if rgb.max() > 1.0:
                rgb /= 255.0
    elif suffix in {".ply", ".pcd"}:
        pcd = o3d.io.read_point_cloud(str(path))
        if len(pcd.points) == 0:
            raise ValueError(f"No points in {path}")
        xyz = np.asarray(pcd.points, dtype=np.float64)
        if pcd.has_colors():
            rgb = np.asarray(pcd.colors, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported format: {suffix} ({path})")
    xyz -= xyz.mean(axis=0)
    return xyz, rgb


def _effective_normal_radius(cfg: PipelineConfig) -> float:
    """Adaptive normal search radius tied to voxel size."""
    if cfg.use_adaptive_normal_radius:
        return cfg.normal_radius_factor * cfg.voxel_size
    return cfg.normal_radius


def preprocess_point_cloud(
    xyz: np.ndarray,
    cfg: PipelineConfig,
    rgb: np.ndarray | None = None,
) -> PreprocessResult:
    """SOR -> ROR -> voxel downsample; estimate normals on the work cloud."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    if rgb is not None and len(rgb) == len(xyz):
        pcd.colors = o3d.utility.Vector3dVector(np.clip(rgb, 0.0, 1.0))

    pcd, _ = pcd.remove_statistical_outlier(
        nb_neighbors=cfg.sor_neighbors,
        std_ratio=cfg.sor_std_ratio,
    )
    pcd, _ = pcd.remove_radius_outlier(
        nb_points=cfg.ror_min_neighbors,
        radius=cfg.ror_radius,
    )

    pcd_work = pcd.voxel_down_sample(cfg.voxel_size)
    normal_radius = _effective_normal_radius(cfg)
    pcd_work.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=normal_radius,
            max_nn=cfg.normal_max_nn,
        )
    )
    try:
        pcd_work.orient_normals_consistent_tangent_plane(k=min(20, len(pcd_work.points) - 1))
    except RuntimeError:
        pcd_work.orient_normals_towards_camera_location(camera_location=np.array([0.0, 0.0, 1.0]))

    xyz_clean = np.asarray(pcd.points, dtype=np.float64)
    xyz_work = np.asarray(pcd_work.points, dtype=np.float64)
    normals = np.asarray(pcd_work.normals, dtype=np.float64)

    rgb_work: np.ndarray | None = None
    if pcd_work.has_colors():
        rgb_work = np.asarray(pcd_work.colors, dtype=np.float64)

    return PreprocessResult(
        xyz_raw=xyz,
        xyz_clean=xyz_clean,
        xyz_work=xyz_work,
        normals=normals,
        pcd_clean=pcd,
        pcd_work=pcd_work,
        rgb_raw=rgb,
        rgb_work=rgb_work,
    )


def visualize_preprocessed(prep: PreprocessResult, title: str = "Cleaned point cloud") -> None:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(prep.xyz_clean)
    pcd.paint_uniform_color([0.7, 0.7, 0.7])
    o3d.visualization.draw_geometries([pcd], window_name=title, width=1280, height=800)


# =============================================================================
# Step 2 – Stem / leaf segmentation
# =============================================================================

STEM_DIRECTION = np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _stem_xy_from_density(xyz: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    """Vertical-density column in XY for the main stem axis."""
    z0, z1 = float(xyz[:, 2].min()), float(xyz[:, 2].max())
    z_cut = z0 + cfg.root_density_z_frac * (z1 - z0)
    low = xyz[xyz[:, 2] <= z_cut]
    if len(low) < 10:
        low = xyz
    cell = cfg.root_xy_cell
    keys = np.floor(low[:, :2] / cell).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    best = int(np.argmax(counts))
    mask = inv == best
    return low[mask, :2].mean(axis=0)


def _pca_descriptors_from_neighbors(nb: np.ndarray) -> dict[str, float]:
    """
    Standard 3-D PCA geometric descriptors from a local neighbourhood.

    Eigenvalues λ1 ≥ λ2 ≥ λ3 (from covariance SVD).
    """
    X = nb - nb.mean(axis=0)
    if len(nb) < 4:
        return {}
    try:
        s = np.linalg.svd(X, compute_uv=False)
    except np.linalg.LinAlgError:
        return {}
    evals = np.sort(np.atleast_1d(s) ** 2)[::-1]
    if evals.size < 3:
        return {}
    l1, l2, l3 = evals[:3]
    l1_safe = l1 + 1e-12
    total = l1 + l2 + l3 + 1e-12
    probs = evals[:3] / total
    probs = np.clip(probs, 1e-12, 1.0)
    return {
        "linearity": float((l1 - l2) / l1_safe),
        "planarity": float((l2 - l3) / l1_safe),
        "scattering": float(l3 / l1_safe),
        "curvature": float(l3 / total),
        "omnivariance": float((l1 * l2 * l3) ** (1.0 / 3.0)),
        "anisotropy": float((l1 - l3) / l1_safe),
        "eigenentropy": float(-np.sum(probs * np.log(probs))),
        "surface_variation": float(l3 / total),
    }


def _compute_multiscale_pca_features(
    xyz: np.ndarray,
    scales: tuple[int, ...],
) -> tuple[PCAFeatures, np.ndarray]:
    """
    Compute PCA descriptors at multiple neighbourhood scales and average them.

    Returns averaged features and k-NN indices from the largest scale.
    """
    n = len(xyz)
    keys = (
        "linearity",
        "planarity",
        "scattering",
        "curvature",
        "omnivariance",
        "anisotropy",
        "eigenentropy",
        "surface_variation",
    )
    accum = {k: np.zeros(n, dtype=np.float64) for k in keys}
    counts = np.zeros(n, dtype=np.int32)
    nn_idx = np.zeros((n, 1), dtype=np.int64)

    for k in scales:
        k_eff = min(k, n)
        if k_eff < 4:
            continue
        nn = NearestNeighbors(n_neighbors=k_eff).fit(xyz)
        _, idx = nn.kneighbors(xyz)
        if k == max(scales):
            nn_idx = idx
        for i in range(n):
            desc = _pca_descriptors_from_neighbors(xyz[idx[i]])
            if not desc:
                continue
            for key in keys:
                accum[key][i] += desc[key]
            counts[i] += 1

    for key in keys:
        valid = counts > 0
        accum[key][valid] /= counts[valid]

    return (
        PCAFeatures(
            linearity=accum["linearity"],
            planarity=accum["planarity"],
            scattering=accum["scattering"],
            curvature=accum["curvature"],
            omnivariance=accum["omnivariance"],
            anisotropy=accum["anisotropy"],
            eigenentropy=accum["eigenentropy"],
            surface_variation=accum["surface_variation"],
        ),
        nn_idx,
    )


def _compute_verticality_deg(normals: np.ndarray) -> np.ndarray:
    """
    Angle (degrees) between each surface normal and the global stem direction [0,0,1].

    Vertical stems have normals ≈ horizontal → angle ≈ 90°.
    """
    nz = np.clip(np.abs(normals @ STEM_DIRECTION), 0.0, 1.0)
    return np.degrees(np.arccos(nz))


def _estimate_adaptive_stem_radius(
    xyz: np.ndarray,
    radial: np.ndarray,
    cfg: PipelineConfig,
) -> float:
    """
    Estimate stem radius from the lower stem core (not leaf petioles).

    Uses median + σ·std on low-Z, low-radial points, capped at stem_radial_max × cap_factor.
    """
    if not cfg.use_adaptive_stem_radius:
        return cfg.stem_radial_max

    z0, z1 = float(xyz[:, 2].min()), float(xyz[:, 2].max())
    base_mask = xyz[:, 2] <= z0 + cfg.root_density_z_frac * (z1 - z0)
    base_radial = radial[base_mask]
    if len(base_radial) < 10:
        base_radial = radial

    core_thresh = float(np.percentile(base_radial, 30))
    core = base_radial[base_radial <= core_thresh]
    if len(core) < 5:
        core = base_radial

    est = float(np.median(core) + cfg.adaptive_stem_radius_sigma * np.std(core))
    floor = cfg.stem_radial_max * cfg.stem_radial_floor_factor
    cap = cfg.stem_radial_max * cfg.stem_radial_cap_factor
    return float(np.clip(est, max(floor, cfg.voxel_size * 2.0), cap))


def _normalize_01(values: np.ndarray, invert: bool = False) -> np.ndarray:
    """Min–max normalize to [0, 1]; optional inversion (high raw → low score)."""
    vmin, vmax = float(values.min()), float(values.max())
    if vmax - vmin < 1e-12:
        out = np.ones_like(values, dtype=np.float64)
    else:
        out = (values - vmin) / (vmax - vmin)
    return 1.0 - out if invert else out


def _compute_stem_scores(
    radial: np.ndarray,
    linearity: np.ndarray,
    curvature: np.ndarray,
    verticality_deg: np.ndarray,
    stem_radius: float,
    cfg: PipelineConfig,
) -> np.ndarray:
    """
    Weighted stem confidence score in [0, 1].

    Stem = small radial + high linearity + low curvature + high verticality (≈90°).
    """
    # Hard radial falloff: zero score beyond stem_radius (avoids petiole bleed)
    radial_score = np.clip(1.0 - radial / max(stem_radius, 1e-9), 0.0, 1.0)
    linearity_score = _normalize_01(linearity)
    curvature_score = _normalize_01(curvature, invert=True)
    verticality_score = _normalize_01(np.abs(verticality_deg - 90.0), invert=True)

    w_r = cfg.stem_score_weight_radial
    w_l = cfg.stem_score_weight_linearity
    w_c = cfg.stem_score_weight_curvature
    w_v = cfg.stem_score_weight_verticality
    w_sum = w_r + w_l + w_c + w_v
    if w_sum < 1e-12:
        w_r, w_l, w_c, w_v = 0.4, 0.3, 0.2, 0.1
        w_sum = 1.0

    return (
        w_r * radial_score
        + w_l * linearity_score
        + w_c * curvature_score
        + w_v * verticality_score
    ) / w_sum


def _region_grow_stem(
    xyz: np.ndarray,
    normals: np.ndarray,
    radial: np.ndarray,
    linearity: np.ndarray,
    curvature: np.ndarray,
    planarity: np.ndarray,
    initial_stem: np.ndarray,
    stem_radius: float,
    cfg: PipelineConfig,
) -> np.ndarray:
    """
    Two-stage stem extraction: high-confidence seeds, then k-NN region growing.

    Growth requires similarity in normals, curvature, linearity, and radial distance.
    """
    n = len(xyz)
    stem_mask = initial_stem.copy()

    seed_mask = (
        initial_stem
        & (linearity >= cfg.stem_seed_linearity_min)
        & (curvature <= cfg.stem_seed_curvature_max)
        & (radial <= stem_radius * cfg.stem_seed_radial_frac)
    )
    if not np.any(seed_mask):
        seed_mask = initial_stem & (radial <= stem_radius * 0.7)
    if not np.any(seed_mask):
        return stem_mask

    k = min(cfg.region_grow_k + 1, n)
    nn = NearestNeighbors(n_neighbors=k).fit(xyz)
    _, nn_idx = nn.kneighbors(xyz)

    queue = list(np.where(seed_mask)[0])
    visited = set(queue)

    while queue:
        i = queue.pop()
        stem_mask[i] = True
        ri, ci, li = radial[i], curvature[i], linearity[i]
        ni = normals[i]
        for j in nn_idx[i]:
            j = int(j)
            if j in visited:
                continue
            if radial[j] > stem_radius:
                continue
            if planarity[j] >= cfg.leaf_planarity_min and curvature[j] > cfg.stem_curvature_max * 0.7:
                continue
            normal_sim = float(np.dot(ni, normals[j]))
            if normal_sim < cfg.region_grow_normal_sim_min:
                continue
            if abs(curvature[j] - ci) > cfg.region_grow_curvature_sim:
                continue
            if abs(linearity[j] - li) > cfg.region_grow_linearity_sim:
                continue
            if abs(radial[j] - ri) > cfg.region_grow_radial_sim:
                continue
            visited.add(j)
            queue.append(j)

    return stem_mask


def _refine_stem_mask(
    stem_mask: np.ndarray,
    radial: np.ndarray,
    planarity: np.ndarray,
    curvature: np.ndarray,
    stem_radius: float,
    cfg: PipelineConfig,
) -> np.ndarray:
    """Hard radial gate and leaf-like geometry rejection on stem candidates."""
    refined = stem_mask.copy()
    refined &= radial <= stem_radius
    leaf_like = (planarity >= cfg.leaf_planarity_min) & (curvature >= cfg.stem_curvature_max * 0.75)
    refined &= ~leaf_like
    return refined


def _remove_small_leaf_components(
    xyz: np.ndarray,
    leaf_mask: np.ndarray,
    cfg: PipelineConfig,
) -> np.ndarray:
    """Remove leaf connected components smaller than min_leaf_component_size."""
    leaf_idx = np.where(leaf_mask)[0]
    if len(leaf_idx) < cfg.min_leaf_component_size:
        return leaf_mask

    leaf_pts = xyz[leaf_idx]
    k = min(cfg.leaf_component_graph_k + 1, len(leaf_pts))
    nn = NearestNeighbors(n_neighbors=k).fit(leaf_pts)
    _, local_nn = nn.kneighbors(leaf_pts)

    parent = np.arange(len(leaf_idx), dtype=np.int64)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    max_edge = cfg.graph_max_edge
    for i in range(len(leaf_idx)):
        for j in local_nn[i, 1:]:
            j = int(j)
            if np.linalg.norm(leaf_pts[i] - leaf_pts[j]) <= max_edge:
                union(i, j)

    roots: dict[int, list[int]] = {}
    for i in range(len(leaf_idx)):
        r = find(i)
        roots.setdefault(r, []).append(i)

    cleaned = leaf_mask.copy()
    for members in roots.values():
        if len(members) < cfg.min_leaf_component_size:
            for m in members:
                cleaned[leaf_idx[m]] = False

    return cleaned


def segment_stem_and_leaf(
    prep: PreprocessResult,
    cfg: PipelineConfig,
) -> SegmentationResult:
    """
    Separate stem (cylindrical, vertical, low curvature) from leaves (planar, curved).

    Uses multi-scale PCA, weighted scoring, and optional region growing.
    """
    xyz = prep.xyz_work
    normals = prep.normals
    stem_xy = _stem_xy_from_density(prep.xyz_clean, cfg)
    radial = np.linalg.norm(xyz[:, :2] - stem_xy, axis=1)

    scales = cfg.feature_scales if cfg.feature_scales else (cfg.feature_k,)
    pca, _ = _compute_multiscale_pca_features(xyz, scales)
    verticality_deg = _compute_verticality_deg(normals)
    verticality = 1.0 - np.abs(normals[:, 2])

    stem_radius = _estimate_adaptive_stem_radius(xyz, radial, cfg)
    stem_score_out = _compute_stem_scores(
        radial,
        pca.linearity,
        pca.curvature,
        verticality_deg,
        stem_radius,
        cfg,
    )
    stem_mask = stem_score_out >= cfg.stem_score_threshold

    if cfg.use_region_growing:
        stem_mask = _region_grow_stem(
            xyz,
            normals,
            radial,
            pca.linearity,
            pca.curvature,
            pca.planarity,
            stem_mask,
            stem_radius,
            cfg,
        )

    stem_mask = _refine_stem_mask(
        stem_mask, radial, pca.planarity, pca.curvature, stem_radius, cfg
    )

    leaf_mask = (~stem_mask) & (
        (pca.planarity >= cfg.leaf_planarity_min)
        | (radial > stem_radius * 0.8)
        | (pca.curvature > cfg.stem_curvature_max)
    )
    unassigned = ~(stem_mask | leaf_mask)
    leaf_mask[unassigned & (radial > stem_radius * 0.5)] = True
    stem_mask[unassigned & ~leaf_mask] = True

    leaf_mask = _remove_small_leaf_components(xyz, leaf_mask, cfg)

    return SegmentationResult(
        stem_mask=stem_mask,
        leaf_mask=leaf_mask,
        stem_points=xyz[stem_mask],
        leaf_points=xyz[leaf_mask],
        verticality=verticality,
        planarity=pca.planarity,
        linearity=pca.linearity,
        curvature=pca.curvature,
        scattering=pca.scattering,
        stem_xy=stem_xy,
        stem_score=stem_score_out,
        radial=radial,
        verticality_deg=verticality_deg,
    )


def visualize_segmentation(prep: PreprocessResult, seg: SegmentationResult) -> None:
    geoms: list[o3d.geometry.Geometry] = []
    if np.any(seg.stem_mask):
        p = o3d.geometry.PointCloud()
        p.points = o3d.utility.Vector3dVector(prep.xyz_work[seg.stem_mask])
        p.paint_uniform_color([0.1, 0.85, 0.2])
        geoms.append(p)
    if np.any(seg.leaf_mask):
        p = o3d.geometry.PointCloud()
        p.points = o3d.utility.Vector3dVector(prep.xyz_work[seg.leaf_mask])
        p.paint_uniform_color([0.9, 0.15, 0.15])
        geoms.append(p)
    o3d.visualization.draw_geometries(geoms, window_name="Segmentation (green=stem, red=leaf)", width=1280, height=800)


# =============================================================================
# Step 3 – k-NN graph
# =============================================================================


def build_plant_graph(xyz: np.ndarray, cfg: PipelineConfig) -> nx.Graph:
    """k-NN graph with Euclidean edge weights."""
    k = min(cfg.graph_k + 1, len(xyz))
    adj = kneighbors_graph(xyz, n_neighbors=k, mode="distance", include_self=False)
    g = nx.Graph()
    g.add_nodes_from(range(len(xyz)))
    cx = adj.tocoo()
    for i, j, d in zip(cx.row, cx.col, cx.data):
        if d <= cfg.graph_max_edge:
            g.add_edge(int(i), int(j), weight=float(d))
    return g


def visualize_graph_overlay(xyz: np.ndarray, graph: nx.Graph, sample_edges: int = 2000) -> None:
    pts = [o3d.geometry.PointCloud()]
    pts[0].points = o3d.utility.Vector3dVector(xyz)
    pts[0].paint_uniform_color([0.75, 0.75, 0.75])
    edges = list(graph.edges())
    if len(edges) > sample_edges:
        rng = np.random.default_rng(0)
        edges = [edges[i] for i in rng.choice(len(edges), sample_edges, replace=False)]
    lines = o3d.geometry.LineSet()
    lines.points = o3d.utility.Vector3dVector(xyz)
    lines.lines = o3d.utility.Vector2iVector(np.asarray(edges, dtype=np.int32))
    lines.paint_uniform_color([0.2, 0.2, 0.9])
    o3d.visualization.draw_geometries(pts + [lines], window_name="k-NN graph overlay", width=1280, height=800)


# =============================================================================
# Step 4 – Stem centerline (Laplacian contraction)
# =============================================================================


def laplacian_contract(
    points: np.ndarray,
    k: int,
    iterations: int,
    contract_weight: float,
    volume_weight: float,
) -> np.ndarray:
    """Iterative Laplacian contraction toward a 1D skeleton."""
    pts = np.asarray(points, dtype=np.float64).copy()
    original = pts.copy()
    n = len(pts)
    if n < 4:
        return pts
    k = min(k + 1, n)
    for _ in range(iterations):
        tree = cKDTree(pts)
        _, nn = tree.query(pts, k=k)
        nn = nn[:, 1:] if k > 1 else nn
        lap = np.zeros_like(pts)
        for i in range(n):
            lap[i] = pts[nn[i]].mean(axis=0) - pts[i]
        pts = pts + contract_weight * lap
        pts = (1.0 - volume_weight) * pts + volume_weight * original
    return pts


def extract_stem_centerline(
    seg: SegmentationResult,
    cfg: PipelineConfig,
) -> StemSkeletonResult:
    """Laplacian contraction on stem points, then Z-slice centroids bottom to top."""
    stem_pts = seg.stem_points
    if len(stem_pts) < 10:
        raise RuntimeError("Too few stem points for centerline extraction.")

    contracted = laplacian_contract(
        stem_pts,
        k=cfg.laplacian_k,
        iterations=cfg.laplacian_iterations,
        contract_weight=cfg.laplacian_contract,
        volume_weight=cfg.laplacian_volume,
    )

    z0, z1 = float(contracted[:, 2].min()), float(contracted[:, 2].max())
    edges = np.arange(z0, z1 + cfg.stem_z_step, cfg.stem_z_step)
    centers: list[np.ndarray] = []
    for i in range(len(edges) - 1):
        band = contracted[(contracted[:, 2] >= edges[i]) & (contracted[:, 2] < edges[i + 1])]
        if len(band) < 2:
            continue
        centers.append(band.mean(axis=0))

    if len(centers) < 2:
        order = np.argsort(contracted[:, 2])
        subs = contracted[order][:: max(1, len(contracted) // 40)]
        points = subs
    else:
        points = np.asarray(centers, dtype=np.float64)
        w = min(cfg.stem_smooth_window, len(points))
        if w >= 3 and w % 2 == 1:
            kernel = np.ones(w) / w
            for d in (0, 1):
                points[:, d] = np.convolve(points[:, d], kernel, mode="same")

    for i in range(1, len(points)):
        if points[i, 2] < points[i - 1, 2]:
            points[i, 2] = points[i - 1, 2] + 1e-6

    return StemSkeletonResult(points=points, ordered_indices=list(range(len(points))))


def visualize_stem_skeleton(stem: StemSkeletonResult) -> None:
    pts = o3d.geometry.PointCloud()
    pts.points = o3d.utility.Vector3dVector(stem.points)
    pts.paint_uniform_color([0.1, 0.35, 0.95])
    lines = o3d.geometry.LineSet()
    lines.points = o3d.utility.Vector3dVector(stem.points)
    if len(stem.points) >= 2:
        lines.lines = o3d.utility.Vector2iVector(
            np.asarray([[i, i + 1] for i in range(len(stem.points) - 1)], dtype=np.int32)
        )
    lines.paint_uniform_color([0.1, 0.35, 0.95])
    o3d.visualization.draw_geometries([pts, lines], window_name="Stem skeleton (blue)", width=1280, height=800)


# =============================================================================
# Step 5 – Leaf cluster detection
# =============================================================================


def _adaptive_dbscan_params(leaf: np.ndarray, cfg: PipelineConfig) -> tuple[float, int]:
    """Estimate DBSCAN eps and min_samples from local point density."""
    if not cfg.use_adaptive_dbscan or len(leaf) < 5:
        return cfg.leaf_cluster_eps, cfg.leaf_cluster_min_points

    k_nn = min(20, len(leaf))
    nn = NearestNeighbors(n_neighbors=k_nn).fit(leaf)
    dists, _ = nn.kneighbors(leaf)

    avg_nn = float(np.median(dists[:, 1])) if dists.shape[1] > 1 else cfg.voxel_size
    eps = max(
        cfg.dbscan_eps_nn_factor * avg_nn,
        cfg.dbscan_eps_voxel_factor * cfg.voxel_size,
        cfg.leaf_cluster_eps * 0.5,
    )

    # Local density: mean neighbours within eps radius (adaptive min_samples)
    local_count = np.sum(dists <= eps, axis=1)
    local_density = float(np.median(local_count))
    min_samples = int(
        np.clip(
            local_density * 0.4,
            cfg.leaf_cluster_min_points,
            max(len(leaf) // 4, cfg.leaf_cluster_min_points),
        )
    )
    min_samples = max(min_samples, 5)
    return eps, min_samples


def _angular_span_deg(angles: np.ndarray) -> float:
    """Angular span in degrees, accounting for wrap-around at ±π."""
    if len(angles) < 2:
        return 0.0
    sorted_a = np.sort(angles)
    gaps = np.diff(np.concatenate([sorted_a, sorted_a[:1] + 2.0 * np.pi]))
    return float(np.degrees(2.0 * np.pi - gaps.max()))


def _min_pairwise_angle_sep_deg(angles: np.ndarray) -> float:
    """Minimum pairwise angular separation in degrees."""
    if len(angles) < 2:
        return 360.0
    sorted_a = np.sort(angles)
    gaps = np.diff(np.concatenate([sorted_a, sorted_a[:1] + 2.0 * np.pi]))
    return float(np.degrees(gaps.max()))


def _split_cluster_by_stem_angle(
    cluster: np.ndarray,
    stem_xy: np.ndarray,
    cfg: PipelineConfig,
) -> list[np.ndarray]:
    """
    Split a merged leaf cluster into sub-clusters by azimuth angle from the stem axis.

    Nearby leaves at the same height often merge in DBSCAN; this separates them by
    the direction they extend from the stem (polar angle in XY).
    """
    min_pts = cfg.leaf_cluster_min_points
    if len(cluster) < max(cfg.leaf_split_min_cluster_size, min_pts * 2):
        return [cluster]

    angles = np.arctan2(cluster[:, 1] - stem_xy[1], cluster[:, 0] - stem_xy[0])
    if _angular_span_deg(angles) < cfg.leaf_split_min_angle_deg:
        return [cluster]

    feat = np.column_stack([np.cos(angles), np.sin(angles)])
    best: list[np.ndarray] = [cluster]
    max_k = min(cfg.leaf_split_max_k, len(cluster) // min_pts)

    for k in range(2, max_k + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        sub_labels = km.fit_predict(feat)
        parts = [cluster[sub_labels == i] for i in range(k)]
        if not all(len(p) >= min_pts for p in parts):
            continue
        cent_angles = np.array(
            [
                np.arctan2(p[:, 1].mean() - stem_xy[1], p[:, 0].mean() - stem_xy[0])
                for p in parts
            ]
        )
        if _min_pairwise_angle_sep_deg(cent_angles) >= cfg.leaf_split_min_angle_deg * 0.6:
            best = parts
            break  # prefer smallest k that separates nearby leaves

    return best


def _split_nearby_leaf_clusters(
    clusters: list[np.ndarray],
    stem_xy: np.ndarray,
    cfg: PipelineConfig,
) -> list[np.ndarray]:
    """Apply angular splitting to oversized clusters; filter by minimum size."""
    if not cfg.split_nearby_leaves:
        return clusters
    split: list[np.ndarray] = []
    for block in clusters:
        parts = _split_cluster_by_stem_angle(block, stem_xy, cfg)
        # One recursive pass if a sub-cluster is still oversized
        for part in parts:
            if len(part) >= cfg.leaf_split_min_cluster_size:
                sub = _split_cluster_by_stem_angle(part, stem_xy, cfg)
                split.extend(sub if len(sub) > 1 else [part])
            else:
                split.append(part)
    split = [c for c in split if len(c) >= cfg.leaf_cluster_min_points]
    split.sort(key=len, reverse=True)
    return split[: cfg.leaf_max_clusters]


def detect_leaf_clusters(seg: SegmentationResult, cfg: PipelineConfig) -> LeafClusterResult:
    """DBSCAN clustering on leaf points with optional adaptive parameters."""
    leaf = seg.leaf_points
    if len(leaf) < cfg.leaf_cluster_min_points:
        return LeafClusterResult(clusters=[], labels=np.array([], dtype=int))

    eps, min_samples = _adaptive_dbscan_params(leaf, cfg)
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(leaf)
    clusters: list[np.ndarray] = []
    for lab in sorted(set(labels.tolist())):
        if lab < 0:
            continue
        block = leaf[labels == lab]
        if len(block) >= cfg.leaf_cluster_min_points:
            clusters.append(block)
    clusters.sort(key=len, reverse=True)
    clusters = clusters[: cfg.leaf_max_clusters]
    clusters = _split_nearby_leaf_clusters(clusters, seg.stem_xy, cfg)
    return LeafClusterResult(clusters=clusters, labels=labels)


def cluster_colors(n: int) -> np.ndarray:
    """Distinct RGB colors (0–1) for up to 20 leaves; cycles if more."""
    palette = np.array(
        [
            [0.90, 0.15, 0.15],
            [0.15, 0.55, 0.95],
            [0.95, 0.65, 0.10],
            [0.55, 0.20, 0.75],
            [0.10, 0.75, 0.35],
            [0.90, 0.40, 0.55],
            [0.25, 0.75, 0.75],
            [0.85, 0.85, 0.15],
            [0.60, 0.40, 0.20],
            [0.40, 0.60, 0.90],
            [0.80, 0.30, 0.10],
            [0.30, 0.80, 0.50],
            [0.70, 0.20, 0.50],
            [0.50, 0.70, 0.20],
            [0.20, 0.30, 0.80],
            [0.95, 0.50, 0.70],
            [0.45, 0.85, 0.85],
            [0.85, 0.55, 0.35],
            [0.35, 0.45, 0.55],
            [0.75, 0.75, 0.45],
        ],
        dtype=np.float64,
    )
    if n <= 0:
        return np.empty((0, 3))
    idx = np.arange(n) % len(palette)
    return palette[idx]


def visualize_leaf_clusters(clusters: list[np.ndarray]) -> None:
    geoms: list[o3d.geometry.Geometry] = []
    cols = cluster_colors(len(clusters))
    for i, c in enumerate(clusters):
        p = o3d.geometry.PointCloud()
        p.points = o3d.utility.Vector3dVector(c)
        p.paint_uniform_color(cols[i].tolist())
        geoms.append(p)
    o3d.visualization.draw_geometries(geoms, window_name="Leaf clusters", width=1280, height=800)


# =============================================================================
# Step 6 – Stem–leaf junction detection
# =============================================================================


def find_leaf_junctions(
    stem: StemSkeletonResult,
    clusters: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest stem skeleton point to each leaf cluster (attachment point)."""
    if not clusters or len(stem.points) == 0:
        return np.empty((0, 3)), np.empty(0, dtype=int)
    stem_tree = cKDTree(stem.points)
    junctions = np.zeros((len(clusters), 3), dtype=np.float64)
    stem_indices = np.zeros(len(clusters), dtype=int)
    for i, cluster in enumerate(clusters):
        dists, _ = stem_tree.query(cluster, k=1)
        j_local = int(np.argmin(dists))
        junctions[i] = cluster[j_local]
        _, j_stem = stem_tree.query(junctions[i].reshape(1, 3), k=1)
        stem_indices[i] = int(j_stem[0])
    return junctions, stem_indices


# =============================================================================
# Step 7 – Leaf skeleton (geodesic midrib)
# =============================================================================


def _leaf_knn_graph(points: np.ndarray, k: int, max_edge: float) -> tuple[csr_matrix, np.ndarray]:
    k = min(k + 1, len(points))
    adj = kneighbors_graph(points, n_neighbors=k, mode="distance", include_self=False)
    adj = adj.maximum(adj.T)
    cx = adj.tocoo()
    mask = cx.data <= max_edge
    rows, cols, data = cx.row[mask], cx.col[mask], cx.data[mask]
    return csr_matrix((data, (rows, cols)), shape=adj.shape), points


def extract_leaf_midrib_path(
    cluster: np.ndarray,
    junction: np.ndarray,
    cfg: PipelineConfig,
) -> np.ndarray | None:
    """
    Geodesic shortest path from junction to leaf tip on the leaf k-NN graph.
    """
    if len(cluster) < 5:
        return None
    csr, pts = _leaf_knn_graph(cluster, cfg.leaf_graph_k, cfg.leaf_graph_max_edge)
    tree = cKDTree(pts)
    _, start = tree.query(junction.reshape(1, 3), k=1)
    start = int(start[0])

    dist = shortest_path(csr, directed=False, indices=start, unweighted=False)
    finite = np.isfinite(dist)
    if not np.any(finite):
        return None
    tip = int(np.argmax(np.where(finite, dist, -1.0)))

    _, pred = shortest_path(
        csr, directed=False, indices=start, return_predecessors=True
    )
    path_rev: list[int] = [tip]
    while path_rev[-1] != start:
        p = int(pred[path_rev[-1]])
        if p < 0:
            return None
        path_rev.append(p)
    path = path_rev[::-1]
    return pts[path]


def extract_all_leaf_skeletons(
    clusters: list[np.ndarray],
    junctions: np.ndarray,
    junction_stem_indices: np.ndarray,
    cfg: PipelineConfig,
) -> LeafSkeletonResult:
    paths: list[np.ndarray] = []
    tips: list[np.ndarray] = []
    kept_j: list[np.ndarray] = []
    kept_si: list[int] = []
    kept_ci: list[int] = []

    for i, cluster in enumerate(clusters):
        if i >= len(junctions):
            break
        junc = junctions[i]
        path = extract_leaf_midrib_path(cluster, junc, cfg)
        if path is None or len(path) < 2:
            continue
        paths.append(path)
        tips.append(path[-1])
        kept_j.append(junc)
        kept_si.append(int(junction_stem_indices[i]))
        kept_ci.append(i)

    return LeafSkeletonResult(
        junctions=np.asarray(kept_j) if kept_j else np.empty((0, 3)),
        junction_stem_indices=np.asarray(kept_si, dtype=int),
        paths=paths,
        tips=np.asarray(tips) if tips else np.empty((0, 3)),
        cluster_indices=kept_ci,
    )


# =============================================================================
# Step 8 – Skeleton smoothing
# =============================================================================


def smooth_path(path: np.ndarray, window: int, polyorder: int) -> np.ndarray:
    """Savitzky–Golay smoothing along a 3D polyline."""
    if len(path) < window:
        return path.copy()
    if window % 2 == 0:
        window += 1
    window = min(window, len(path) if len(path) % 2 == 1 else len(path) - 1)
    if window < polyorder + 2:
        return path.copy()
    out = np.zeros_like(path)
    for d in range(3):
        out[:, d] = savgol_filter(path[:, d], window_length=window, polyorder=polyorder)
    return out


def smooth_skeletons(
    stem: np.ndarray,
    leaf_paths: list[np.ndarray],
    cfg: PipelineConfig,
) -> tuple[np.ndarray, list[np.ndarray]]:
    sm_stem = smooth_path(stem, cfg.smooth_window, cfg.smooth_polyorder)
    sm_leaves = [smooth_path(p, cfg.smooth_window, cfg.smooth_polyorder) for p in leaf_paths]
    return sm_stem, sm_leaves


# =============================================================================
# Step 9 – Final plant skeleton graph (tree)
# =============================================================================


def build_plant_skeleton_graph(
    stem: np.ndarray,
    leaf_sk: LeafSkeletonResult,
) -> PlantSkeletonGraph:
    """
    Tree graph: stem chain from base + leaf midrib branches at junctions.
    """
    g = nx.Graph()
    positions: list[np.ndarray] = []
    roles: list[str] = []
    stem_edges: list[tuple[int, int]] = []
    leaf_edges: list[tuple[int, int]] = []

    # Stem nodes
    for i, p in enumerate(stem):
        nid = len(positions)
        positions.append(p)
        roles.append("stem_base" if i == 0 else ("stem_top" if i == len(stem) - 1 else "stem"))
        g.add_node(nid, role=roles[-1], z=float(p[2]))
        if i > 0:
            g.add_edge(nid - 1, nid, edge_type="stem", weight=float(np.linalg.norm(p - stem[i - 1])))
            stem_edges.append((nid - 1, nid))

    root = 0
    for li, path in enumerate(leaf_sk.paths):
        if len(path) < 2:
            continue
        j_stem = int(leaf_sk.junction_stem_indices[li]) if li < len(leaf_sk.junction_stem_indices) else 0
        j_stem = min(j_stem, len(stem) - 1)

        # Junction node on stem (reuse existing stem node)
        parent = j_stem

        # Leaf path nodes (skip first if duplicate of junction)
        prev = parent
        for k, pt in enumerate(path):
            if k == 0:
                continue
            nid = len(positions)
            positions.append(pt)
            role = "leaf_tip" if k == len(path) - 1 else "leaf_midrib"
            roles.append(role)
            g.add_node(nid, role=role, leaf_id=li)
            w = float(np.linalg.norm(pt - positions[prev]))
            g.add_edge(prev, nid, edge_type="leaf", weight=w, leaf_id=li)
            leaf_edges.append((prev, nid))
            prev = nid

    # Verify tree (may add stem root if disconnected leaf branches exist)
    if not nx.is_tree(g) and len(g) > 0:
        components = list(nx.connected_components(g))
        if len(components) > 1:
            main = max(components, key=len)
            for comp in components:
                if comp == main:
                    continue
                g.add_edge(root, min(comp), edge_type="bridge", weight=0.0)

    return PlantSkeletonGraph(
        graph=g,
        node_positions=np.asarray(positions, dtype=np.float64),
        node_roles=roles,
        stem_edge_indices=stem_edges,
        leaf_edge_indices=leaf_edges,
    )


# =============================================================================
# Step 10 – Measurements
# =============================================================================


def _path_length(path: np.ndarray) -> float:
    if len(path) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))


def _leaf_angle_deg(junction: np.ndarray, tip: np.ndarray) -> float:
    """Angle (deg) between junction→tip direction and the vertical axis."""
    v = tip - junction
    v_norm = float(np.linalg.norm(v))
    if v_norm < 1e-9:
        return 0.0
    cos_a = abs(v[2]) / v_norm
    return math.degrees(math.acos(min(1.0, cos_a)))


def compute_measurements(
    stem: np.ndarray,
    leaf_sk: LeafSkeletonResult,
    skel_graph: PlantSkeletonGraph,
) -> Measurements:
    """
    Compute plant-level and per-leaf metrics.

    Per-leaf (one value per detected leaf cluster):
      - insertion_heights_m: Z-coordinate of the stem–leaf junction point
      - leaf_angles_deg: angle between the junction→tip vector and vertical [0, 90]
      - leaf_lengths_m: geodesic path length along the leaf midrib skeleton
    """
    stem_len = _path_length(stem)
    leaf_lengths = [_path_length(p) for p in leaf_sk.paths]
    heights = [float(j[2]) for j in leaf_sk.junctions]
    angles = [
        _leaf_angle_deg(j, t)
        for j, t in zip(leaf_sk.junctions, leaf_sk.tips)
    ]
    total = stem_len + sum(leaf_lengths)
    return Measurements(
        stem_length_m=stem_len,
        leaf_lengths_m=leaf_lengths,
        n_leaves=len(leaf_sk.paths),
        insertion_heights_m=heights,
        leaf_angles_deg=angles,
        total_skeleton_length_m=total,
    )


def export_leaf_measurements_csv(measurements: Measurements, path: Path) -> None:
    """Write just the per-leaf measurements table (no plant summary) to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["leaf_id", "insertion_height_m", "leaf_angle_deg", "geodesic_length_m"])
        for i, (height, angle, length) in enumerate(
            zip(
                measurements.insertion_heights_m,
                measurements.leaf_angles_deg,
                measurements.leaf_lengths_m,
            ),
            start=1,
        ):
            w.writerow([i, f"{height:.6f}", f"{angle:.2f}", f"{length:.6f}"])


def export_measurements_csv(measurements: Measurements, path: Path) -> None:
    """Write plant summary and all per-leaf measurements to one CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "leaf_id", "metric", "value", "unit"])
        w.writerow(["summary", "", "stem_length", f"{measurements.stem_length_m:.6f}", "m"])
        w.writerow(["summary", "", "n_leaves", measurements.n_leaves, "count"])
        w.writerow(
            [
                "summary",
                "",
                "total_skeleton_length",
                f"{measurements.total_skeleton_length_m:.6f}",
                "m",
            ]
        )
        w.writerow([])
        w.writerow(
            [
                "leaf",
                "leaf_id",
                "insertion_height_m",
                "leaf_angle_deg",
                "geodesic_length_m",
            ]
        )
        for i, (height, angle, length) in enumerate(
            zip(
                measurements.insertion_heights_m,
                measurements.leaf_angles_deg,
                measurements.leaf_lengths_m,
            ),
            start=1,
        ):
            w.writerow(
                [
                    "leaf",
                    i,
                    f"{height:.6f}",
                    f"{angle:.2f}",
                    f"{length:.6f}",
                ]
            )


def save_outputs(result: PipelineResult, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    def _ply(name: str, pts: np.ndarray, color: list[float]) -> None:
        p = o3d.geometry.PointCloud()
        p.points = o3d.utility.Vector3dVector(pts)
        p.paint_uniform_color(color)
        o3d.io.write_point_cloud(str(out_dir / name), p)

    _ply("stem_points.ply", result.segmentation.stem_points, [0.1, 0.85, 0.2])
    _ply("leaf_points.ply", result.segmentation.leaf_points, [0.9, 0.15, 0.15])
    _ply("stem_skeleton.ply", result.smoothed_stem, [0.1, 0.35, 0.95])

    with (out_dir / "skeleton_graph_edges.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node_a", "node_b", "edge_type", "weight"])
        for u, v, data in result.skeleton_graph.graph.edges(data=True):
            w.writerow([u, v, data.get("edge_type", ""), data.get("weight", 0.0)])

    nx.write_gexf(result.skeleton_graph.graph, out_dir / "plant_skeleton_graph.gexf")
    export_leaf_measurements_csv(result.measurements, out_dir / "leaf_measurements.csv")
    export_measurements_csv(result.measurements, out_dir / "measurements.csv")
    print(f"Outputs saved to {out_dir}")


# =============================================================================
# Step 11 – PyVista interactive viewer
# =============================================================================


def pyvista_viewer(result: PipelineResult, prep: PreprocessResult) -> None:
    """
    Interactive viewer with keyboard layer toggles.

    Keys: 1=cloud  2=stem pts  3=leaf pts  4=stem skel  5=leaf skels
          6=junctions  7=tips  8=leaf labels  q=quit

    Each leaf cluster and midrib skeleton uses a distinct color; leaf numbers
    are shown near the mid-point of each leaf skeleton.
    """
    plotter = pv.Plotter(window_size=(1400, 900), title="Plant skeleton")
    actors: dict[str, Any] = {}
    visible = {
        "cloud": True,
        "stem_pts": True,
        "leaf_pts": True,
        "stem_skel": True,
        "leaf_skel": True,
        "junctions": True,
        "tips": True,
        "leaf_labels": True,
    }

    def _set_visibility(actor: Any, show: bool) -> None:
        if isinstance(actor, list):
            for a in actor:
                a.SetVisibility(show)
        else:
            actor.SetVisibility(show)

    def _add_pts(key: str, pts: np.ndarray, color: str, size: float = 3.0) -> None:
        if len(pts) == 0:
            return
        cloud = pv.PolyData(pts)
        actors[key] = plotter.add_points(cloud, color=color, point_size=size, render_points_as_spheres=True)

    def _add_colored_leaf_clusters(key: str, clusters: list[np.ndarray], size: float = 3.0) -> None:
        if not clusters:
            return
        colors = cluster_colors(len(clusters))
        pts_list: list[np.ndarray] = []
        rgb_list: list[np.ndarray] = []
        for i, cluster in enumerate(clusters):
            if len(cluster) == 0:
                continue
            pts_list.append(cluster)
            rgb_list.append(np.tile(colors[i], (len(cluster), 1)))
        if not pts_list:
            return
        cloud = pv.PolyData(np.vstack(pts_list))
        cloud["rgb"] = (np.vstack(rgb_list) * 255).astype(np.uint8)
        actors[key] = plotter.add_points(
            cloud,
            scalars="rgb",
            rgb=True,
            point_size=size,
            render_points_as_spheres=True,
        )

    def _add_colored_leaf_skeletons(key: str, paths: list[np.ndarray], line_width: float = 5.0) -> None:
        if not paths:
            return
        colors = cluster_colors(len(paths))
        line_actors: list[Any] = []
        for i, path in enumerate(paths):
            if len(path) < 2:
                continue
            segments: list[pv.PolyData] = []
            for j in range(len(path) - 1):
                segments.append(pv.Line(path[j], path[j + 1]))
            merged = segments[0]
            for seg in segments[1:]:
                merged = merged.merge(seg)
            line_actors.append(
                plotter.add_mesh(merged, color=tuple(colors[i]), line_width=line_width)
            )
        if line_actors:
            actors[key] = line_actors

    def _add_leaf_number_labels(key: str, paths: list[np.ndarray]) -> None:
        if not paths:
            return
        stem_xy = result.segmentation.stem_xy
        label_pts: list[np.ndarray] = []
        label_text: list[str] = []
        for i, path in enumerate(paths):
            if len(path) == 0:
                continue
            mid_idx = max(0, int(len(path) * 0.55))
            pt = path[mid_idx].copy()
            # Nudge label outward from stem so it sits above the leaf surface
            radial = pt[:2] - stem_xy
            radial_norm = float(np.linalg.norm(radial))
            if radial_norm > 1e-9:
                outward = radial / radial_norm
                pt[:2] += outward * 0.012
            pt[2] += 0.010
            label_pts.append(pt)
            label_text.append(f"Leaf {i + 1}")
        if not label_pts:
            return
        actors[key] = plotter.add_point_labels(
            np.asarray(label_pts),
            label_text,
            font_size=16,
            point_size=0,
            show_points=False,
            shape="rounded_rect",
            shape_opacity=0.85,
            margin=4,
            bold=True,
            text_color="white",
            shape_color="black",
            always_visible=True,
        )

    _add_pts("cloud", prep.xyz_clean, "lightgray", size=2.0)
    _add_pts("stem_pts", result.segmentation.stem_points, "green", size=4.0)
    _add_colored_leaf_clusters("leaf_pts", result.leaf_clusters.clusters, size=3.0)

    stem = result.smoothed_stem
    if len(stem) >= 2:
        stem_lines = [pv.Line(stem[i], stem[i + 1]) for i in range(len(stem) - 1)]
        merged = stem_lines[0]
        for seg in stem_lines[1:]:
            merged = merged.merge(seg)
        actors["stem_skel"] = plotter.add_mesh(merged, color="blue", line_width=6)

    _add_colored_leaf_skeletons("leaf_skel", result.smoothed_leaf_paths)
    _add_pts("junctions", result.leaf_skeleton.junctions, "magenta", size=10.0)
    _add_pts("tips", result.leaf_skeleton.tips, "cyan", size=10.0)
    _add_leaf_number_labels("leaf_labels", result.smoothed_leaf_paths)

    def _toggle(name: str) -> None:
        if name not in actors:
            return
        visible[name] = not visible[name]
        _set_visibility(actors[name], visible[name])
        plotter.render()

    plotter.add_key_event("1", lambda: _toggle("cloud"))
    plotter.add_key_event("2", lambda: _toggle("stem_pts"))
    plotter.add_key_event("3", lambda: _toggle("leaf_pts"))
    plotter.add_key_event("4", lambda: _toggle("stem_skel"))
    plotter.add_key_event("5", lambda: _toggle("leaf_skel"))
    plotter.add_key_event("6", lambda: _toggle("junctions"))
    plotter.add_key_event("7", lambda: _toggle("tips"))
    plotter.add_key_event("8", lambda: _toggle("leaf_labels"))

    plotter.add_text(
        "Keys: 1=cloud 2=stem 3=leaves (colored) 4=stem skel 5=leaf skels 6=junctions 7=tips 8=labels",
        font_size=10,
    )
    plotter.show()


# =============================================================================
# Full pipeline
# =============================================================================


def run_pipeline(
    input_path: Path,
    cfg: PipelineConfig,
    show_o3d_steps: bool = False,
    show_pyvista: bool = True,
) -> PipelineResult:
    print(f"[1] Loading & preprocessing: {input_path}")
    xyz, rgb = load_point_cloud(input_path)
    print(f"    Raw points: {len(xyz):,}")
    prep = preprocess_point_cloud(xyz, cfg, rgb=rgb)
    print(f"    Clean: {len(prep.xyz_clean):,} | Work: {len(prep.xyz_work):,}")
    if show_o3d_steps:
        visualize_preprocessed(prep)

    print("[2] Stem / leaf segmentation")
    seg = segment_stem_and_leaf(prep, cfg)
    print(f"    Stem: {len(seg.stem_points):,} | Leaf: {len(seg.leaf_points):,}")
    if show_o3d_steps:
        visualize_segmentation(prep, seg)

    print("[3] k-NN graph")
    plant_graph = build_plant_graph(prep.xyz_work, cfg)
    print(f"    Nodes: {plant_graph.number_of_nodes():,} | Edges: {plant_graph.number_of_edges():,}")
    if show_o3d_steps:
        visualize_graph_overlay(prep.xyz_work, plant_graph)

    print("[4] Stem centerline (Laplacian contraction)")
    stem_sk = extract_stem_centerline(seg, cfg)
    print(f"    Stem skeleton points: {len(stem_sk.points)}")
    if show_o3d_steps:
        visualize_stem_skeleton(stem_sk)

    print("[5] Leaf cluster detection")
    leaf_clusters = detect_leaf_clusters(seg, cfg)
    print(f"    Clusters: {len(leaf_clusters.clusters)}")
    if show_o3d_steps and leaf_clusters.clusters:
        visualize_leaf_clusters(leaf_clusters.clusters)

    print("[6] Stem–leaf junctions")
    junctions, j_stem_idx = find_leaf_junctions(stem_sk, leaf_clusters.clusters)
    print(f"    Junctions: {len(junctions)}")

    print("[7] Leaf midrib skeletons (geodesic paths)")
    leaf_sk = extract_all_leaf_skeletons(
        leaf_clusters.clusters, junctions, j_stem_idx, cfg
    )
    print(f"    Leaf skeletons: {len(leaf_sk.paths)}")

    print("[8] Smoothing skeletons")
    sm_stem, sm_leaves = smooth_skeletons(stem_sk.points, leaf_sk.paths, cfg)

    print("[9] Plant skeleton graph")
    skel_graph = build_plant_skeleton_graph(sm_stem, leaf_sk)
    print(f"    Graph nodes: {skel_graph.graph.number_of_nodes()} | edges: {skel_graph.graph.number_of_edges()}")
    print(f"    Is tree: {nx.is_tree(skel_graph.graph)}")

    print("[10] Measurements")
    measurements = compute_measurements(sm_stem, leaf_sk, skel_graph)
    print(f"    Stem length: {measurements.stem_length_m:.3f} m")
    print(f"    Leaves: {measurements.n_leaves} | Total skeleton: {measurements.total_skeleton_length_m:.3f} m")
    for i, (h, a, L) in enumerate(
        zip(
            measurements.insertion_heights_m,
            measurements.leaf_angles_deg,
            measurements.leaf_lengths_m,
        ),
        start=1,
    ):
        print(
            f"    Leaf {i}: insertion_height={h:.4f} m, "
            f"angle={a:.1f} deg, geodesic_length={L:.4f} m"
        )

    result = PipelineResult(
        preprocess=prep,
        segmentation=seg,
        plant_graph=plant_graph,
        stem_skeleton=stem_sk,
        leaf_clusters=leaf_clusters,
        leaf_skeleton=leaf_sk,
        smoothed_stem=sm_stem,
        smoothed_leaf_paths=sm_leaves,
        skeleton_graph=skel_graph,
        measurements=measurements,
    )

    save_outputs(result, cfg.output_dir)

    if show_pyvista:
        print("[11] Opening PyVista viewer (keys 1–7 toggle layers)")
        pyvista_viewer(result, prep)

    return result


# =============================================================================
# IoU evaluation vs CloudCompare .bin (+ Manual | Bin viewer)
# =============================================================================


@dataclass
class MatchRow:
    gt_id: int
    pred_id: int | None
    name: str
    iou: float
    intersection: int
    union: int
    gt_count: int
    pred_count: int


def load_las_xyz_uncentered(path: Path) -> np.ndarray:
    """Load LAS/LAZ XYZ without recentering (world coordinates)."""
    path = _resolve_readable_cloud_path(Path(path))
    las = laspy.read(str(path))
    return np.column_stack(
        [np.asarray(las.x, float), np.asarray(las.y, float), np.asarray(las.z, float)]
    )


def load_manual_labels(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (xyz, classification) from manual GT LAS."""
    las = laspy.read(str(path))
    xyz = np.column_stack(
        [np.asarray(las.x, float), np.asarray(las.y, float), np.asarray(las.z, float)]
    )
    gt = np.asarray(las.classification, dtype=np.int32)
    return xyz, gt


def _read_asc_xyz(path: Path) -> np.ndarray:
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("//") or s.startswith("#"):
                continue
            parts = s.replace(",", " ").split()
            if len(parts) < 3:
                continue
            try:
                rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
            except ValueError:
                continue
    if not rows:
        raise ValueError(f"No XYZ points in ASC: {path}")
    return np.asarray(rows, dtype=np.float64)


_CLOUDCOMPARE_FLATPAK_ID = "org.cloudcompare.CloudCompare"


def _find_cloudcompare_executable(*access_dirs: Path) -> list[str]:
    """
    Locate a usable CloudCompare CLI and return it as a command prefix.

    Order: configured Windows path, an executable on PATH, then the Flatpak build
    (Linux). For Flatpak, each of `access_dirs` is exposed to the sandbox so
    CloudCompare can read the .bin and write the ASC export.
    """
    if CLOUDCOMPARE_EXE.is_file():
        return [str(CLOUDCOMPARE_EXE)]
    for name in ("CloudCompare", "cloudcompare", "CloudCompare.AppImage"):
        which = shutil.which(name)
        if which:
            return [which]
    flatpak = shutil.which("flatpak")
    if flatpak:
        probe = subprocess.run(
            [flatpak, "info", _CLOUDCOMPARE_FLATPAK_ID], capture_output=True, text=True, check=False
        )
        if probe.returncode == 0:
            fs_args = [f"--filesystem={Path(d).resolve()}" for d in access_dirs]
            return [flatpak, "run", *fs_args, _CLOUDCOMPARE_FLATPAK_ID]
    raise FileNotFoundError(
        f"CloudCompare not found at {CLOUDCOMPARE_EXE}, on PATH, or as a Flatpak."
        " Install CloudCompare or export the .bin clouds to ASC manually."
    )


def export_bin_geometry_to_asc(bin_path: Path, export_dir: Path) -> list[Path]:
    """
    Export every entity in a CloudCompare .bin to ASC via CLI.

    Unlike export_bin_clouds_to_asc (built for GT .bin files that bundle one
    labelled sub-cloud per class), this accepts any number of sub-clouds —
    for plain single-plant geometry bins such as Plant_LR_<id>.bin.
    """
    export_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(
        set(export_dir.glob("*.asc")) | set(bin_path.parent.glob(f"{bin_path.stem}_*.asc"))
    )
    if existing:
        return existing

    cc_cmd = _find_cloudcompare_executable(bin_path.parent, export_dir)
    for old in export_dir.glob("*.asc"):
        old.unlink()

    print(f"    Exporting CloudCompare .bin via CLI -> {export_dir}")
    proc = subprocess.run(
        [
            *cc_cmd,
            "-SILENT",
            "-O",
            str(bin_path.resolve()),
            "-C_EXPORT_FMT",
            "ASC",
            "-PREC",
            "6",
            "-ADD_HEADER",
            "-AUTO_SAVE",
            "OFF",
            "-SAVE_CLOUDS",
        ],
        cwd=str(export_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    stem = bin_path.stem
    produced = list(bin_path.parent.glob(f"{stem}_*.asc")) + list(export_dir.glob("*.asc"))
    unique = {p.name: p for p in produced}
    if not unique:
        raise RuntimeError(
            "CloudCompare export produced no ASC files.\n"
            f"stdout:\n{proc.stdout[-2000:]}\nstderr:\n{proc.stderr[-2000:]}"
        )
    for name, src in sorted(unique.items()):
        dst = export_dir / name
        if src.resolve() != dst.resolve():
            if dst.exists():
                dst.unlink()
            src.replace(dst)
    return sorted(export_dir.glob("*.asc"))


def load_plant_geometry_from_bin(bin_path: Path, cache_dir: Path | None = None) -> np.ndarray:
    """Load just the XYZ geometry from a single-plant CloudCompare .bin (any cloud count)."""
    cache = cache_dir or (bin_path.parent / "iou_evaluation" / f"{bin_path.stem}_asc")
    asc_files = export_bin_geometry_to_asc(bin_path, cache)
    xyz = np.vstack([_read_asc_xyz(p) for p in asc_files])
    print(f"    Loaded {len(xyz):,} points from .bin ({len(asc_files)} cloud(s))")
    return xyz


def export_bin_clouds_to_asc(bin_path: Path, export_dir: Path) -> list[Path]:
    """Export each entity in the CloudCompare .bin as ASC via CLI."""
    export_dir.mkdir(parents=True, exist_ok=True)

    def _indexed(files: list[Path]) -> dict[int, Path]:
        by_idx: dict[int, Path] = {}
        for asc in files:
            parts = asc.stem.split("_")
            idx = None
            for i, part in enumerate(parts):
                if (
                    part.isdigit()
                    and int(part) <= 50
                    and i + 1 < len(parts)
                    and len(parts[i + 1]) >= 4
                    and parts[i + 1][:4].isdigit()
                ):
                    idx = int(part)
                    break
            if idx is None:
                continue
            prev = by_idx.get(idx)
            if prev is None or asc.stat().st_mtime >= prev.stat().st_mtime:
                by_idx[idx] = asc
        return by_idx

    # Prefer any previously-exported ASC files in the cache or next to the .bin.
    existing = _indexed(
        list(export_dir.glob("*.asc")) + list(bin_path.parent.glob(f"{bin_path.stem}_*.asc"))
    )
    if len(existing) >= 2:
        return [existing[i] for i in sorted(existing)]

    cc_cmd = _find_cloudcompare_executable(bin_path.parent, export_dir)

    for old in export_dir.glob("*.asc"):
        old.unlink()

    print(f"    Exporting CloudCompare .bin via CLI -> {export_dir}")
    proc = subprocess.run(
        [
            *cc_cmd,
            "-SILENT",
            "-O",
            str(bin_path.resolve()),
            "-C_EXPORT_FMT",
            "ASC",
            "-PREC",
            "6",
            "-ADD_HEADER",
            "-AUTO_SAVE",
            "OFF",
            "-SAVE_CLOUDS",
        ],
        cwd=str(export_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    stem = bin_path.stem
    produced = list(bin_path.parent.glob(f"{stem}_*.asc")) + list(export_dir.glob("*.asc"))
    unique = {p.name: p for p in produced}
    if not unique:
        raise RuntimeError(
            "CloudCompare export produced no ASC files.\n"
            f"stdout:\n{proc.stdout[-2000:]}\nstderr:\n{proc.stderr[-2000:]}"
        )

    for name, src in sorted(unique.items()):
        dst = export_dir / name
        if src.resolve() != dst.resolve():
            if dst.exists():
                dst.unlink()
            src.replace(dst)

    existing = _indexed(list(export_dir.glob("*.asc")))
    if len(existing) < 2:
        raise RuntimeError(f"Expected multiple bin clouds, found {len(existing)} in {export_dir}")
    return [existing[i] for i in sorted(existing)]


def _read_asc_xyz_and_class(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Read ASC XYZ and optional trailing Classification column."""
    rows: list[list[float]] = []
    classes: list[float] = []
    has_class = False
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        header = ""
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("//") or s.startswith("#"):
                header = s.lower()
                has_class = "classification" in header
                continue
            parts = s.replace(",", " ").split()
            if len(parts) < 3:
                continue
            try:
                rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
                if has_class and len(parts) >= 4:
                    classes.append(float(parts[-1]))
            except ValueError:
                continue
    if not rows:
        raise ValueError(f"No XYZ points in ASC: {path}")
    xyz = np.asarray(rows, dtype=np.float64)
    cls_arr = (
        np.asarray(classes, dtype=np.float64)
        if classes and len(classes) == len(rows)
        else None
    )
    return xyz, cls_arr


def _find_matching_geometry_input(bin_path: Path) -> Path | None:
    """Find a LAS/PLY/PCD file matching the given .bin stem, if present."""
    bin_path = Path(bin_path)
    stems = {bin_path.stem}
    stem_parts = bin_path.stem.replace("_", " ").split()
    if len(stem_parts) > 1:
        stems.add("".join(stem_parts[:2]))
    search_roots = [
        bin_path.parent,
        bin_path.parent.parent,
        Path(__file__).resolve().parent,
        Path(__file__).resolve().parent.parent,
    ]
    seen: set[Path] = set()
    for root in search_roots:
        if not root.exists():
            continue
        for pattern in ("*.las", "*.laz", "*.ply", "*.pcd"):
            for candidate in root.rglob(pattern):
                if candidate in seen:
                    continue
                seen.add(candidate)
                if candidate.stem == bin_path.stem:
                    return candidate
                if any(candidate.stem.startswith(stem) for stem in stems):
                    return candidate
                if any(stem in candidate.name for stem in stems):
                    return candidate
    return None


def load_plant_from_bin(
    bin_path: Path,
    *,
    cache_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load plant XYZ + GT class labels from a single CloudCompare .bin.

    Each cloud entity is one class. Class ids come from the ASC Classification
    column when present; otherwise from the cloud export index.
    Returns (xyz, labels) with one row per point (no separate LAS / manual file).
    """
    cache = cache_dir or (
        bin_path.parent / "iou_evaluation" / f"{bin_path.stem}_asc"
    )
    asc_files = export_bin_clouds_to_asc(bin_path, cache)

    by_idx: dict[int, Path] = {}
    for asc in asc_files:
        parts = asc.stem.split("_")
        idx = None
        for i, part in enumerate(parts):
            if (
                part.isdigit()
                and int(part) <= 50
                and i + 1 < len(parts)
                and len(parts[i + 1]) >= 4
                and parts[i + 1][:4].isdigit()
            ):
                idx = int(part)
                break
        if idx is None:
            continue
        prev = by_idx.get(idx)
        if prev is None or asc.stat().st_mtime >= prev.stat().st_mtime:
            by_idx[idx] = asc
    asc_files = [by_idx[i] for i in sorted(by_idx)]

    all_pts: list[np.ndarray] = []
    all_cls: list[np.ndarray] = []
    print(f"    Bin clouds used: {len(asc_files)}")
    for cloud_idx, asc in enumerate(asc_files):
        pts, cls_col = _read_asc_xyz_and_class(asc)
        n = len(pts)
        if cls_col is not None and len(np.unique(cls_col)) == 1:
            cid = int(np.unique(cls_col)[0])
        elif cls_col is not None:
            # Mixed classification in one cloud — keep per-point values
            all_pts.append(pts)
            all_cls.append(cls_col.astype(np.int32))
            print(f"    mixed classes in {asc.name}: n={n:,}")
            continue
        else:
            cid = cloud_idx  # fallback: export order
            print(f"    Warning: no Classification in {asc.name}; using index {cid}")
        all_pts.append(pts)
        all_cls.append(np.full(n, cid, dtype=np.int32))
        print(f"    class {cid}: {n:,} pts from {asc.name}")

    xyz = np.vstack(all_pts)
    labels = np.concatenate(all_cls).astype(np.int32)
    print(
        f"    Loaded {len(xyz):,} points from .bin; "
        f"classes={sorted(int(i) for i in np.unique(labels))}"
    )
    return xyz, labels


def labels_from_bin_clouds(
    bin_path: Path,
    reference_xyz: np.ndarray,
    *,
    cache_dir: Path | None = None,
) -> np.ndarray:
    """Map GT labels from the .bin onto ``reference_xyz`` by nearest neighbour."""
    bin_xyz, bin_labels = load_plant_from_bin(bin_path, cache_dir=cache_dir)
    _, nn = cKDTree(bin_xyz).query(reference_xyz, k=1, workers=-1)
    labels = bin_labels[nn].astype(np.int32)
    print(
        f"    Labelled {len(labels):,} reference points from {len(bin_xyz):,} bin pts; "
        f"classes={sorted(int(i) for i in np.unique(labels))}"
    )
    return labels


def classify_plant_for_iou(
    xyz: np.ndarray,
    cfg: PipelineConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Geometry-only stem + leaf-instance labels (original XYZ frame)."""
    center = xyz.mean(axis=0)
    xyz_c = xyz - center
    prep = preprocess_point_cloud(xyz_c, cfg, rgb=None)
    seg = segment_stem_and_leaf(prep, cfg)
    leaf = detect_leaf_clusters(seg, cfg)

    n = len(prep.xyz_work)
    pred_work = np.full(n, -1, dtype=np.int32)
    pred_work[seg.stem_mask] = 0
    leaf_idx = np.where(seg.leaf_mask)[0]
    if leaf_idx.size and leaf.clusters:
        leaf_pts = prep.xyz_work[leaf_idx]
        labs = np.full(len(leaf_idx), -1, dtype=np.int32)
        assigned = np.zeros(len(leaf_idx), dtype=bool)
        match_eps = max(cfg.leaf_cluster_eps, cfg.voxel_size * 2.5)
        for cid, cluster in enumerate(leaf.clusters):
            d, _ = cKDTree(cluster).query(leaf_pts, k=1, workers=-1)
            take = (d <= match_eps) & (~assigned)
            labs[take] = cid + 1
            assigned[take] = True
        if not np.all(assigned):
            rem = np.where(~assigned)[0]
            trees = [cKDTree(c) for c in leaf.clusters]
            for i in rem:
                dists = [t.query(leaf_pts[i], k=1)[0] for t in trees]
                labs[i] = int(np.argmin(dists)) + 1
        pred_work[leaf_idx] = labs

    unlabeled = pred_work < 0
    if np.any(unlabeled) and np.any(pred_work >= 0):
        known = prep.xyz_work[~unlabeled]
        known_l = pred_work[~unlabeled]
        _, nn = cKDTree(known).query(prep.xyz_work[unlabeled], k=1, workers=-1)
        pred_work[unlabeled] = known_l[nn]
    elif np.any(unlabeled):
        pred_work[unlabeled] = 0

    return prep.xyz_work + center, pred_work


def propagate_labels(
    xyz_work: np.ndarray,
    pred_work: np.ndarray,
    xyz_full: np.ndarray,
) -> np.ndarray:
    _, nn = cKDTree(xyz_work).query(xyz_full, k=1, workers=-1)
    return pred_work[nn].astype(np.int32)


def _pair_iou(
    pred: np.ndarray, gt: np.ndarray, pred_id: int, gt_id: int
) -> tuple[float, int, int, int, int]:
    p = pred == pred_id
    g = gt == gt_id
    inter = int(np.count_nonzero(p & g))
    union = int(np.count_nonzero(p | g))
    iou = float(inter / union) if union else 0.0
    return iou, inter, union, int(np.count_nonzero(g)), int(np.count_nonzero(p))


def compute_matched_mapping(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    min_match_iou: float = 0.05,
) -> tuple[list[MatchRow], dict[str, float], float]:
    rows: list[MatchRow] = []
    iou, inter, union, gt_n, pred_n = _pair_iou(pred, gt, 0, 0)
    rows.append(MatchRow(0, 0, "stem", iou, inter, union, gt_n, pred_n))

    pred_leaf_ids = sorted(int(i) for i in np.unique(pred) if i > 0)
    gt_leaf_ids = sorted(int(i) for i in np.unique(gt) if i > 0)
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()

    if pred_leaf_ids and gt_leaf_ids:
        cost = np.zeros((len(pred_leaf_ids), len(gt_leaf_ids)), dtype=np.float64)
        for i, pid in enumerate(pred_leaf_ids):
            for j, gid in enumerate(gt_leaf_ids):
                cost[i, j] = -_pair_iou(pred, gt, pid, gid)[0]
        for i, j in zip(*linear_sum_assignment(cost)):
            pid, gid = pred_leaf_ids[i], gt_leaf_ids[j]
            iou_ij, inter, union, gt_n, pred_n = _pair_iou(pred, gt, pid, gid)
            if iou_ij < min_match_iou:
                continue
            rows.append(
                MatchRow(gid, pid, f"leaf_{gid}", iou_ij, inter, union, gt_n, pred_n)
            )
            matched_gt.add(gid)
            matched_pred.add(pid)

    for gid in gt_leaf_ids:
        if gid not in matched_gt:
            n = int(np.count_nonzero(gt == gid))
            rows.append(MatchRow(gid, None, f"leaf_{gid}", 0.0, 0, n, n, 0))
    for pid in pred_leaf_ids:
        if pid not in matched_pred:
            n = int(np.count_nonzero(pred == pid))
            rows.append(
                MatchRow(-1, pid, f"pred_leaf_{pid}_unmatched", 0.0, 0, n, 0, n)
            )

    rows.sort(
        key=lambda r: (
            0 if r.gt_id == 0 else 1 if r.gt_id > 0 else 2,
            r.gt_id if r.gt_id >= 0 else 999,
            r.pred_id if r.pred_id is not None else 999,
        )
    )

    def _bin_iou(a: np.ndarray, b: np.ndarray) -> float:
        inter = int(np.count_nonzero(a & b))
        union = int(np.count_nonzero(a | b))
        return float(inter / union) if union else float("nan")

    binary = {
        "stem_iou": _bin_iou(pred == 0, gt == 0),
        "leaf_iou": _bin_iou(pred > 0, gt > 0),
    }
    scored = [r.iou for r in rows if r.gt_id >= 0]
    mean_iou = float(np.mean(scored)) if scored else float("nan")
    return rows, binary, mean_iou


def print_mapping_table(
    rows: list[MatchRow],
    binary: dict[str, float],
    mean_iou: float,
    *,
    title: str,
) -> str:
    lines = [
        title,
        "-" * 77,
        f"{'GT':>4} {'Pred':>6}  {'Name':<26} {'IoU':>8} {'GT pts':>9} {'Pred pts':>9} {'Inter':>9}",
        "-" * 77,
    ]
    for r in rows:
        pred_s = "-" if r.pred_id is None else str(r.pred_id)
        lines.append(
            f"{r.gt_id:>4} {pred_s:>6}  {r.name:<26} {r.iou:8.4f} "
            f"{r.gt_count:>9,} {r.pred_count:>9,} {r.intersection:>9,}"
        )
    lines.append("-" * 77)
    lines.append(
        f"Binary stem IoU={binary['stem_iou']:.4f}  |  "
        f"Binary leaf IoU={binary['leaf_iou']:.4f}  |  Mean IoU={mean_iou:.4f}"
    )
    text = "\n".join(lines)
    print(text)
    return text


def write_iou_report(
    path: Path,
    rows: list[MatchRow],
    binary: dict[str, float],
    mean_iou: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["gt_id", "pred_id", "name", "iou", "intersection", "union", "gt_count", "pred_count"]
        )
        for r in rows:
            w.writerow(
                [
                    r.gt_id,
                    "" if r.pred_id is None else r.pred_id,
                    r.name,
                    f"{r.iou:.6f}",
                    r.intersection,
                    r.union,
                    r.gt_count,
                    r.pred_count,
                ]
            )
        w.writerow([])
        w.writerow(["binary_stem_iou", f"{binary['stem_iou']:.6f}"])
        w.writerow(["binary_leaf_iou", f"{binary['leaf_iou']:.6f}"])
        w.writerow(["mean_iou", f"{mean_iou:.6f}"])


def labels_to_rgb(labels: np.ndarray) -> np.ndarray:
    rgb = np.zeros((len(labels), 3), dtype=np.float64)
    for i, lab in enumerate(labels):
        li = int(lab)
        rgb[i] = CLASS_COLORS.get(li, UNMATCHED_COLOR)
    return rgb


def _subsample(xyz: np.ndarray, *arrays: np.ndarray, max_pts: int = 100_000):
    if len(xyz) <= max_pts:
        return (xyz, *arrays)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(xyz), max_pts, replace=False)
    return (xyz[idx], *(a[idx] for a in arrays))


def _class_label_anchors(
    pts: np.ndarray,
    labels: np.ndarray,
    *,
    name_of,
) -> tuple[np.ndarray, list[str]]:
    """One label position per class: outward tip of the segment (readable on blades)."""
    stem_mask = labels == 0
    stem_xy = (
        pts[stem_mask, :2].mean(axis=0)
        if np.any(stem_mask)
        else pts[:, :2].mean(axis=0)
    )
    anchors: list[np.ndarray] = []
    texts: list[str] = []
    for cid in sorted(int(i) for i in np.unique(labels) if i >= 0):
        mask = labels == cid
        if not np.any(mask):
            continue
        seg = pts[mask]
        # Prefer points near the outer / upper tip so the name sits on the leaf.
        radial = np.linalg.norm(seg[:, :2] - stem_xy, axis=1)
        tip_score = 0.65 * radial + 0.35 * (seg[:, 2] - seg[:, 2].min())
        tip = seg[int(np.argmax(tip_score))].copy()
        rvec = tip[:2] - stem_xy
        rn = float(np.linalg.norm(rvec))
        if rn > 1e-9:
            tip[:2] += (rvec / rn) * 0.018
        tip[2] += 0.012
        anchors.append(tip)
        texts.append(name_of(cid))
    if not anchors:
        return np.zeros((0, 3), dtype=np.float64), []
    return np.asarray(anchors, dtype=np.float64), texts


def visualize_gt_vs_prediction(
    xyz: np.ndarray,
    pred: np.ndarray,
    gt: np.ndarray,
    match_rows: list[MatchRow],
    table_text: str,
) -> None:
    """Side-by-side: CloudCompare .bin GT | Python prediction, with class names on plant."""
    remapped = np.full_like(pred, -1)
    remapped[pred == 0] = 0
    for r in match_rows:
        if r.gt_id > 0 and r.pred_id is not None:
            remapped[pred == r.pred_id] = r.gt_id
    for pid in np.unique(pred):
        pid = int(pid)
        if pid <= 0:
            continue
        if not any(r.pred_id == pid and r.gt_id > 0 for r in match_rows):
            remapped[pred == pid] = 100 + pid

    origin = xyz.mean(axis=0)
    xyz_v, gt_v, rem_v = _subsample(xyz, gt, remapped, max_pts=100_000)
    pts = xyz_v - origin
    cloud_g = pv.PolyData(pts)
    cloud_g["rgb"] = (labels_to_rgb(gt_v) * 255).astype(np.uint8)
    cloud_p = pv.PolyData(pts)
    cloud_p["rgb"] = (labels_to_rgb(rem_v) * 255).astype(np.uint8)

    def _gt_name(cid: int) -> str:
        return "stem" if cid == 0 else f"leaf_{cid}"

    def _pred_name(cid: int) -> str:
        if cid == 0:
            return "stem"
        if cid >= 100:
            return f"pred_{cid - 100}"
        return f"leaf_{cid}"

    gt_anchors, gt_texts = _class_label_anchors(pts, gt_v, name_of=_gt_name)
    pred_anchors, pred_texts = _class_label_anchors(pts, rem_v, name_of=_pred_name)

    plotter = pv.Plotter(
        shape=(1, 2),
        window_size=(1700, 900),
        title="CloudCompare .bin GT | Python prediction",
    )
    plotter.set_background("white")

    def _add_labels(anchors: np.ndarray, texts: list[str]) -> None:
        if len(texts) == 0:
            return
        plotter.add_point_labels(
            anchors,
            texts,
            font_size=14,
            point_size=0,
            show_points=False,
            shape="rounded_rect",
            shape_opacity=0.85,
            margin=3,
            bold=True,
            text_color="white",
            shape_color="black",
            always_visible=True,
        )

    plotter.subplot(0, 0)
    plotter.add_text("CloudCompare .bin GT", font_size=14, color="black")
    plotter.add_mesh(cloud_g, scalars="rgb", rgb=True, point_size=3.0)
    _add_labels(gt_anchors, gt_texts)

    plotter.subplot(0, 1)
    plotter.add_text("Python classification", font_size=14, color="black")
    plotter.add_mesh(cloud_p, scalars="rgb", rgb=True, point_size=3.0)
    _add_labels(pred_anchors, pred_texts)

    plotter.subplot(0, 0)
    short = table_text.splitlines()[:16]
    plotter.add_text("\n".join(short), position="upper_left", font_size=9, color="black")
    plotter.link_views()
    print("\nClose the PyVista window to finish.\n")
    plotter.show()


def run_iou_evaluation(
    bin_path: Path,
    cfg: PipelineConfig,
    output_dir: Path,
    *,
    visualize: bool = True,
    min_match_iou: float = 0.05,
) -> None:
    """
    Segment the plant geometrically and score IoU against labels stored in the
    CloudCompare ``.bin`` (single-file geometry + GT).
    """
    print(f"[1] Plant .bin (geometry + GT): {bin_path}")
    xyz, gt = load_plant_from_bin(bin_path)
    print(f"    Points: {len(xyz):,}")
    print(
        f"    GT class counts: "
        + ", ".join(
            f"{c}:{int(np.count_nonzero(gt == c)):,}"
            for c in sorted(int(i) for i in np.unique(gt) if i >= 0)
        )
    )

    print("[2] Geometric classification (stem + leaf clusters) — no GT labels used")
    xyz_work, pred_work = classify_plant_for_iou(xyz, cfg)
    pred = propagate_labels(xyz_work, pred_work, xyz)
    print(
        f"    Work points: {len(xyz_work):,} | "
        f"Pred classes: {sorted(int(i) for i in np.unique(pred))}"
    )

    print("[3] IoU: Python prediction  vs  CloudCompare .bin GT")
    rows, binary, mean_iou = compute_matched_mapping(
        pred, gt, min_match_iou=min_match_iou
    )
    table = print_mapping_table(
        rows, binary, mean_iou, title="Python prediction  vs  CloudCompare .bin GT"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_iou_report(output_dir / "iou_python_vs_bin.csv", rows, binary, mean_iou)
    print(f"[4] Wrote IoU CSV -> {output_dir / 'iou_python_vs_bin.csv'}")

    if visualize:
        print("[5] Viewer: CloudCompare .bin GT | Python prediction")
        visualize_gt_vs_prediction(xyz, pred, gt, rows, table)


# =============================================================================
# Growth-stage tracking (multi-date comparison)
# =============================================================================
#
# Treats every "<date>pc_kinematic_calibration" folder discovered on disk as one
# growth stage (one scan date), and every "Plant_LR_<id>.bin" inside it as the
# same physical plant tracked across stages. For each (plant, stage) pair the
# normal 11-step skeleton pipeline is run headlessly; per-leaf measurements are
# reduced to one row per plant/stage and written to growth_summary.csv, then
# plotted over time so growth patterns can be compared across plants and stages.

_PLANT_ID_RE = re.compile(r"Plant_LR_(\d+)\.bin$", re.IGNORECASE)
# Later scan stages (July) come as one LAS per plant, numbered right-to-left
# (RL_plant01 = the row's last plant = Plant_LR_14) plus, optionally, a single
# CloudCompare .bin holding the whole stage's manual segmentation (one cloud per plant).
_RL_PLANT_RE = re.compile(r"RL_plant(\d+)\.las$", re.IGNORECASE)
_RL_SEGMENTED_DIR = "Segmented_plant"
_RL_SEGMENTATION_BIN = "plants_only_csf_manual_segmentation.bin"
_ASC_CLOUD_INDEX_RE = re.compile(r"_(\d+)_\d{4}-\d{2}-\d{2}_")


def _stage_date_from_dirname(name: str) -> str | None:
    """Parse a leading YYMMDD from a stage folder name into an ISO date string."""
    digits = "".join(ch for ch in name if ch.isdigit())[:6]
    if len(digits) < 6:
        return None
    yy, mm, dd = digits[0:2], digits[2:4], digits[4:6]
    try:
        return date(2000 + int(yy), int(mm), int(dd)).isoformat()
    except ValueError:
        return None


def _rl_plant_files(stage_dir: Path) -> dict[int, Path]:
    """RL_plant<NN>.las files in a stage's Segmented_plant folder, keyed by NN."""
    seg_dir = stage_dir / _RL_SEGMENTED_DIR
    if not seg_dir.is_dir():
        return {}
    return {
        int(m.group(1)): f
        for f in seg_dir.glob("RL_plant*.las")
        if (m := _RL_PLANT_RE.search(f.name))
    }


def _is_stage_dir(d: Path) -> bool:
    return bool(list(d.glob("Plant_LR_*.bin"))) or bool(_rl_plant_files(d))


def _resolve_plant_dir(stage_root: Path) -> Path | None:
    """
    The folder that actually holds a stage's plant files. Exports often nest one
    more folder (same name, or a Drive-download wrapper such as
    '230705pc_kinematic_calibration-20261103T214939Z-1-001/230705pc_kinematic_calibration').
    """
    if _is_stage_dir(stage_root):
        return stage_root
    nested = stage_root / stage_root.name
    if nested.is_dir() and _is_stage_dir(nested):
        return nested
    for child in sorted(stage_root.iterdir()):
        if child.is_dir() and _is_stage_dir(child):
            return child
    return None


def discover_growth_stages(root: Path) -> list[tuple[str, str, Path]]:
    """Find growth-stage folders under root; returns (label, iso_date, plant_dir) sorted by date."""
    stages: list[tuple[str, str, Path]] = []
    for child in sorted(Path(root).iterdir()):
        if not child.is_dir() or "kinematic_calibration" not in child.name.lower():
            continue
        plant_dir = _resolve_plant_dir(child)
        if plant_dir is None:
            continue
        stage_date = _stage_date_from_dirname(child.name)
        if stage_date is None:
            continue
        stages.append((plant_dir.name, stage_date, plant_dir))
    stages.sort(key=lambda s: s[1])
    return stages


def _stage_plant_ids(plant_dir: Path) -> set[int]:
    """Plant_LR ids available in one stage (RL numbering is converted to LR)."""
    ids = {
        int(m.group(1))
        for f in plant_dir.glob("Plant_LR_*.bin")
        if (m := _PLANT_ID_RE.search(f.name))
    }
    if ids:
        return ids
    rl = _rl_plant_files(plant_dir)
    n = len(rl)
    return {n + 1 - k for k in rl}


def discover_common_plant_ids(stages: list[tuple[str, str, Path]]) -> list[int]:
    """Plant ids (Plant_LR numbering) present in every discovered stage."""
    id_sets = [_stage_plant_ids(plant_dir) for _, _, plant_dir in stages]
    if not id_sets:
        return []
    common = set.intersection(*id_sets)
    return sorted(common)


def _read_asc_xyz_fast(path: Path) -> np.ndarray:
    """Fast XYZ reader for large CloudCompare ASC exports (falls back to _read_asc_xyz)."""
    try:
        import pandas as pd

        df = pd.read_csv(path, sep=" ", comment="/", header=None, usecols=[0, 1, 2])
        xyz = df.to_numpy(dtype=np.float64)
        if len(xyz):
            return xyz
    except Exception:
        pass
    return _read_asc_xyz(path)


def _load_segmentation_bin_clouds(bin_path: Path) -> list[np.ndarray]:
    """Every cloud of a multi-cloud segmentation .bin, in CloudCompare export order."""
    cache = bin_path.parent / "iou_evaluation" / f"{bin_path.stem}_asc"
    asc_files = export_bin_geometry_to_asc(bin_path, cache)

    def _idx(p: Path) -> int:
        m = _ASC_CLOUD_INDEX_RE.search(p.name)
        return int(m.group(1)) if m else 10_000

    return [_read_asc_xyz_fast(p) for p in sorted(asc_files, key=_idx)]


_RL_STAGE_CACHE: dict[Path, dict[int, np.ndarray]] = {}


def _load_rl_stage(stage_dir: Path) -> dict[int, np.ndarray]:
    """
    All plants of an RL-format stage, keyed by Plant_LR id.

    Source of truth, per stage:
      * the stage's own manual-segmentation .bin when it holds a cloud for every
        plant -- each LAS plant is matched to the bin cloud with the nearest XY
        centroid (Hungarian assignment), so extra clouds such as ground are ignored;
      * otherwise the Segmented_plant/RL_plant<NN>.las files.
    This matters because a stage's Segmented_plant folder can be a copy of another
    date's segmentation; plant positions do not move between scans, so the LAS
    centroids remain a valid key for matching.
    """
    key = stage_dir.resolve()
    if key in _RL_STAGE_CACHE:
        return _RL_STAGE_CACHE[key]

    las_files = _rl_plant_files(stage_dir)
    n = len(las_files)
    rl_nums = sorted(las_files)
    las_xyz = {k: load_las_xyz_uncentered(las_files[k]) for k in rl_nums}

    clouds: list[np.ndarray] = []
    seg_bin = stage_dir / _RL_SEGMENTATION_BIN
    if seg_bin.is_file():
        try:
            clouds = _load_segmentation_bin_clouds(seg_bin)
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            print(f"    [warn] could not read {seg_bin.name} ({exc}); using LAS files")

    by_lr: dict[int, np.ndarray] = {}
    if len(clouds) >= n:
        las_c = np.array([las_xyz[k][:, :2].mean(axis=0) for k in rl_nums])
        bin_c = np.array([c[:, :2].mean(axis=0) for c in clouds])
        cost = np.linalg.norm(las_c[:, None, :] - bin_c[None, :, :], axis=2)
        rows, cols = linear_sum_assignment(cost)
        for r, c in zip(rows, cols):
            by_lr[n + 1 - rl_nums[r]] = clouds[c]
        print(
            f"    [{stage_dir.name}] using {seg_bin.name}: {len(clouds)} cloud(s), "
            f"{n} plant(s) matched (max centroid offset {cost[rows, cols].max():.3f} m)"
        )
    else:
        if clouds:
            print(
                f"    [{stage_dir.name}] {seg_bin.name} holds only {len(clouds)} cloud(s) "
                f"for {n} plant(s); using {_RL_SEGMENTED_DIR}/RL_plant*.las"
            )
        for k in rl_nums:
            by_lr[n + 1 - k] = las_xyz[k]

    _RL_STAGE_CACHE[key] = by_lr
    return by_lr


def load_stage_plant_xyz(plant_dir: Path, plant_id: int) -> np.ndarray:
    """XYZ for Plant_LR_<plant_id> at one stage, whatever format the stage uses."""
    bin_path = plant_dir / f"Plant_LR_{plant_id}.bin"
    if bin_path.is_file():
        return load_plant_geometry_from_bin(bin_path)
    if _rl_plant_files(plant_dir):
        plants = _load_rl_stage(plant_dir)
        if plant_id not in plants:
            raise FileNotFoundError(f"Plant_LR_{plant_id} not in {plant_dir}")
        xyz = plants[plant_id]
        print(f"    Loaded {len(xyz):,} points (RL-format stage)")
        return xyz
    raise FileNotFoundError(f"No data for Plant_LR_{plant_id} in {plant_dir}")


def _measurements_to_growth_record(
    plant_id: int,
    stage_label: str,
    stage_date: str,
    m: Measurements,
) -> GrowthStageRecord:
    lengths = m.leaf_lengths_m
    angles = m.leaf_angles_deg
    heights = m.insertion_heights_m
    return GrowthStageRecord(
        plant_id=f"Plant_LR_{plant_id}",
        stage_label=stage_label,
        stage_date=stage_date,
        days_from_first=0,
        stem_length_m=m.stem_length_m,
        n_leaves=m.n_leaves,
        total_leaf_length_m=float(sum(lengths)),
        mean_leaf_length_m=float(np.mean(lengths)) if lengths else 0.0,
        max_leaf_length_m=float(np.max(lengths)) if lengths else 0.0,
        mean_insertion_height_m=float(np.mean(heights)) if heights else 0.0,
        mean_leaf_angle_deg=float(np.mean(angles)) if angles else 0.0,
        total_skeleton_length_m=m.total_skeleton_length_m,
    )


def run_growth_analysis(
    stages: list[tuple[str, str, Path]],
    plant_ids: list[int],
    cfg: PipelineConfig,
    output_root: Path,
) -> list[GrowthStageRecord]:
    """Run the skeleton pipeline for every (plant, stage) pair and collect traits."""
    records: list[GrowthStageRecord] = []

    for plant_id in plant_ids:
        for stage_label, stage_date, plant_dir in stages:
            if plant_id not in _stage_plant_ids(plant_dir):
                print(f"    [skip] Plant_LR_{plant_id} missing at stage {stage_date}")
                continue
            print(f"--- Plant_LR_{plant_id}  |  stage {stage_date} ({stage_label}) ---")
            try:
                xyz = load_stage_plant_xyz(plant_dir, plant_id)
            except (FileNotFoundError, RuntimeError, ValueError) as exc:
                print(f"    [skip] Plant_LR_{plant_id} @ {stage_date}: could not load ({exc})")
                continue

            stage_out_dir = output_root / f"Plant_LR_{plant_id}" / stage_date
            stage_cfg = replace(cfg, output_dir=stage_out_dir)
            tmp_las = stage_out_dir / "_geometry_cache.las"
            _write_xyz_las(tmp_las, xyz)

            try:
                result = run_pipeline(
                    tmp_las, stage_cfg, show_o3d_steps=False, show_pyvista=False
                )
            except Exception as exc:  # pipeline failures should not abort the whole batch
                print(f"    [skip] Plant_LR_{plant_id} @ {stage_date}: pipeline failed ({exc})")
                continue

            records.append(
                _measurements_to_growth_record(
                    plant_id, stage_label, stage_date, result.measurements
                )
            )

    if records:
        first_date = min(r.stage_date for r in records)
        for r in records:
            r.days_from_first = (
                date.fromisoformat(r.stage_date) - date.fromisoformat(first_date)
            ).days

    return records


def export_growth_summary_csv(records: list[GrowthStageRecord], path: Path) -> None:
    """One row per (plant, stage): the structural traits used for growth comparison."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "plant_id",
                "stage_label",
                "stage_date",
                "days_from_first",
                "stem_length_m",
                "n_leaves",
                "total_leaf_length_m",
                "mean_leaf_length_m",
                "max_leaf_length_m",
                "mean_insertion_height_m",
                "mean_leaf_angle_deg",
                "total_skeleton_length_m",
            ]
        )
        for r in sorted(records, key=lambda r: (r.plant_id, r.days_from_first)):
            w.writerow(
                [
                    r.plant_id,
                    r.stage_label,
                    r.stage_date,
                    r.days_from_first,
                    f"{r.stem_length_m:.6f}",
                    r.n_leaves,
                    f"{r.total_leaf_length_m:.6f}",
                    f"{r.mean_leaf_length_m:.6f}",
                    f"{r.max_leaf_length_m:.6f}",
                    f"{r.mean_insertion_height_m:.6f}",
                    f"{r.mean_leaf_angle_deg:.2f}",
                    f"{r.total_skeleton_length_m:.6f}",
                ]
            )


def compute_growth_increments(records: list[GrowthStageRecord]) -> list[GrowthInterval]:
    """Growth between every pair of consecutive scan stages, per plant."""
    by_plant: dict[str, list[GrowthStageRecord]] = {}
    for r in records:
        by_plant.setdefault(r.plant_id, []).append(r)

    intervals: list[GrowthInterval] = []
    for plant_id in sorted(by_plant):
        recs = sorted(by_plant[plant_id], key=lambda r: r.days_from_first)
        for a, b in zip(recs, recs[1:]):
            intervals.append(
                GrowthInterval(
                    plant_id=plant_id,
                    from_date=a.stage_date,
                    to_date=b.stage_date,
                    days=b.days_from_first - a.days_from_first,
                    stem_length_start_m=a.stem_length_m,
                    stem_length_end_m=b.stem_length_m,
                    stem_length_growth_m=b.stem_length_m - a.stem_length_m,
                    n_leaves_start=a.n_leaves,
                    n_leaves_end=b.n_leaves,
                    n_leaves_growth=b.n_leaves - a.n_leaves,
                    leaf_length_start_m=a.total_leaf_length_m,
                    leaf_length_end_m=b.total_leaf_length_m,
                    leaf_length_growth_m=b.total_leaf_length_m - a.total_leaf_length_m,
                )
            )
    return intervals


def export_growth_increments_csv(intervals: list[GrowthInterval], path: Path) -> None:
    """One row per plant per stage-to-stage interval: start/end values and growth."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "plant_id",
                "from_date",
                "to_date",
                "days",
                "stem_length_start_m",
                "stem_length_end_m",
                "stem_length_growth_m",
                "n_leaves_start",
                "n_leaves_end",
                "n_leaves_growth",
                "leaf_length_start_m",
                "leaf_length_end_m",
                "leaf_length_growth_m",
            ]
        )
        for iv in intervals:
            w.writerow(
                [
                    iv.plant_id,
                    iv.from_date,
                    iv.to_date,
                    iv.days,
                    f"{iv.stem_length_start_m:.6f}",
                    f"{iv.stem_length_end_m:.6f}",
                    f"{iv.stem_length_growth_m:.6f}",
                    iv.n_leaves_start,
                    iv.n_leaves_end,
                    iv.n_leaves_growth,
                    f"{iv.leaf_length_start_m:.6f}",
                    f"{iv.leaf_length_end_m:.6f}",
                    f"{iv.leaf_length_growth_m:.6f}",
                ]
            )


_GROWTH_METRICS: tuple[tuple[str, str, str], ...] = (
    ("stem_length_m", "Stem length (m)", "stem_length_growth.png"),
    ("total_leaf_length_m", "Total leaf length (m)", "leaf_length_growth.png"),
    ("n_leaves", "Leaf count", "leaf_count_growth.png"),
    ("mean_leaf_angle_deg", "Mean leaf angle from vertical (deg)", "leaf_angle_growth.png"),
)


def _stage_mean(records: list[GrowthStageRecord], attr: str, day: int) -> float:
    vals = [getattr(r, attr) for r in records if r.days_from_first == day]
    return float(np.mean(vals)) if vals else float("nan")


def generate_growth_graphs(records: list[GrowthStageRecord], output_dir: Path) -> list[Path]:
    """Per-metric line charts (one line per plant + a mean trend) plus a combined dashboard."""
    output_dir.mkdir(parents=True, exist_ok=True)
    by_plant: dict[str, list[GrowthStageRecord]] = {}
    for r in records:
        by_plant.setdefault(r.plant_id, []).append(r)
    for plant_id in by_plant:
        by_plant[plant_id].sort(key=lambda r: r.days_from_first)
    stage_days = sorted({r.days_from_first for r in records})
    palette = plt.get_cmap("tab20")
    saved: list[Path] = []

    def _plot_metric(ax: Any, attr: str, ylabel: str) -> None:
        for i, (plant_id, recs) in enumerate(sorted(by_plant.items())):
            xs = [r.days_from_first for r in recs]
            ys = [getattr(r, attr) for r in recs]
            ax.plot(xs, ys, marker="o", color=palette(i % 20), alpha=0.7, linewidth=1.3, label=plant_id)
        mean_ys = [_stage_mean(records, attr, d) for d in stage_days]
        ax.plot(stage_days, mean_ys, color="black", linewidth=2.5, linestyle="--", label="Mean (all plants)")
        ax.set_xlabel("Days since first scan")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)

    for attr, ylabel, fname in _GROWTH_METRICS:
        fig, ax = plt.subplots(figsize=(7, 5))
        _plot_metric(ax, attr, ylabel)
        ax.set_title(f"Maize growth: {ylabel} across stages")
        if len(by_plant) <= 12:
            ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        out_path = output_dir / fname
        fig.savefig(out_path, dpi=160)
        plt.close(fig)
        saved.append(out_path)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (attr, ylabel, _fname) in zip(axes.flat, _GROWTH_METRICS):
        _plot_metric(ax, attr, ylabel)
        ax.set_title(ylabel, fontsize=10)
    fig.suptitle("Maize structural-trait growth across stages", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    dash_path = output_dir / "growth_dashboard.png"
    fig.savefig(dash_path, dpi=160)
    plt.close(fig)
    saved.append(dash_path)

    return saved


def _plant_number(plant_id: str) -> int:
    try:
        return int(plant_id.rsplit("_", 1)[-1])
    except ValueError:
        return 0


# Categorical slots 1-4 (blue, orange, aqua, yellow) from the documented palette,
# in fixed order. Grouped bars only put neighbouring intervals side by side, so the
# adjacent-pairs check applies: validate_palette.js --mode light -> all PASS (worst
# CVD dE 9.1). Aqua/yellow sit below 3:1 vs the surface, so the legend + the
# growth_increments.csv table carry the values.
_INTERVAL_BAR_COLORS: tuple[str, ...] = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")


def generate_growth_interval_chart(intervals: list[GrowthInterval], output_dir: Path) -> Path:
    """Grouped bar chart: stem-length growth during each stage interval, all plants."""
    output_dir.mkdir(parents=True, exist_ok=True)
    by_plant: dict[str, list[GrowthInterval]] = {}
    for iv in intervals:
        by_plant.setdefault(iv.plant_id, []).append(iv)
    for plant_id in by_plant:
        by_plant[plant_id].sort(key=lambda iv: iv.from_date)

    plant_ids = sorted(by_plant, key=_plant_number)
    n_intervals = max((len(ivs) for ivs in by_plant.values()), default=0)
    interval_labels = ["" for _ in range(n_intervals)]
    for ivs in by_plant.values():
        for i, iv in enumerate(ivs):
            interval_labels[i] = f"{iv.from_date[5:]} → {iv.to_date[5:]}"

    x = np.arange(len(plant_ids))
    width = 0.8 / max(n_intervals, 1)

    fig, ax = plt.subplots(figsize=(12, 5.5))
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")

    for i in range(n_intervals):
        ys = [by_plant[pid][i].stem_length_growth_m if i < len(by_plant[pid]) else 0.0 for pid in plant_ids]
        offset = (i - (n_intervals - 1) / 2) * width
        ax.bar(
            x + offset, ys, width=width * 0.92,
            color=_INTERVAL_BAR_COLORS[i % len(_INTERVAL_BAR_COLORS)],
            label=interval_labels[i],
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f"#{_plant_number(pid)}" for pid in plant_ids], color="#52514e")
    ax.set_xlabel("Plant", color="#52514e")
    ax.set_ylabel("Stem length growth (m)", color="#0b0b0b")
    ax.set_title("Stem-length growth per stage interval, all plants", color="#0b0b0b", fontsize=13)
    ax.axhline(0, color="#c3c2b7", linewidth=1)
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(colors="#898781")
    ax.legend(title="Stage interval", frameon=False, fontsize=9, title_fontsize=9)

    out_path = output_dir / "growth_stage_intervals.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


# Five scan stages do not fit an all-pairs-safe categorical set (validator: every
# 5-hue combination fails the normal-vision floor when all points overlap), so the
# growth overlay is drawn as small multiples instead: one panel per scan date on a
# shared scale, the current stage in series blue and every earlier stage in a
# recessive grey behind it, so growth reads as the blue extending past the grey.
_OVERLAY_CURRENT_COLOR = "#2a78d6"
_OVERLAY_PREVIOUS_COLOR = "#c3c2b7"
_CHART_SURFACE = "#fcfcfb"
_INK_PRIMARY = "#0b0b0b"
_INK_SECONDARY = "#52514e"
_INK_MUTED = "#898781"
_GRID = "#e1e0d9"


def _load_plant_stage_points(stage_dir: Path) -> np.ndarray | None:
    """Combine a plant/stage's saved stem + leaf point clouds (from save_outputs)."""
    parts: list[np.ndarray] = []
    for name in ("stem_points.ply", "leaf_points.ply"):
        p = stage_dir / name
        if not p.is_file():
            continue
        pcd = o3d.io.read_point_cloud(str(p))
        pts = np.asarray(pcd.points, dtype=np.float64)
        if len(pts):
            parts.append(pts)
    if not parts:
        return None
    return np.vstack(parts)


def _align_to_stem_base(points: np.ndarray, stage_dir: Path) -> np.ndarray:
    """Translate points so the stem base (lowest stem slice) sits at the XY/Z origin."""
    base_xy = np.zeros(2)
    base_z = float(points[:, 2].min())
    stem_path = stage_dir / "stem_points.ply"
    if stem_path.is_file():
        stem_pts = np.asarray(o3d.io.read_point_cloud(str(stem_path)).points, dtype=np.float64)
        if len(stem_pts):
            base_z = float(stem_pts[:, 2].min())
            low = stem_pts[stem_pts[:, 2] <= base_z + 0.01]
            if len(low):
                base_xy = low[:, :2].mean(axis=0)
    aligned = points.copy()
    aligned[:, 0] -= base_xy[0]
    aligned[:, 1] -= base_xy[1]
    aligned[:, 2] -= base_z
    return aligned


def _format_growth_annotation(plant_id: str, intervals_by_plant: dict[str, list[GrowthInterval]]) -> str | None:
    """'Stem height' block: start height, then +growth per interval, cm, monospace-aligned."""
    ivs = intervals_by_plant.get(plant_id)
    if not ivs:
        return None
    ivs = sorted(ivs, key=lambda iv: iv.from_date)
    lines = [
        "Stem height (growth)",
        f"{ivs[0].from_date}  {ivs[0].stem_length_start_m * 100:5.1f} cm",
    ]
    for iv in ivs:
        sign = "+" if iv.stem_length_growth_m >= 0 else "-"
        lines.append(
            f"{iv.to_date}  {iv.stem_length_end_m * 100:5.1f} cm "
            f"({sign}{abs(iv.stem_length_growth_m) * 100:.1f} cm / {iv.days}d)"
        )
    return "\n".join(lines)


def _plant_stage_points_aligned(
    plant_id: int, stage_dates: list[str], analysis_root: Path
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for stage_date in stage_dates:
        stage_dir = analysis_root / f"Plant_LR_{plant_id}" / stage_date
        pts = _load_plant_stage_points(stage_dir)
        if pts is not None:
            out[stage_date] = _align_to_stem_base(pts, stage_dir)
    return out


def _draw_plant_overlay_figure(
    plant_id: int,
    aligned_by_date: dict[str, np.ndarray],
    annotation: str | None,
    out_path: Path,
    max_points_per_stage: int = 4000,
) -> Path:
    """Small multiples: one 3D panel per scan date, earlier stages ghosted in grey."""
    rng = np.random.default_rng(0)
    dates = sorted(aligned_by_date)
    sampled: dict[str, np.ndarray] = {}
    for d in dates:
        pts = aligned_by_date[d]
        if len(pts) > max_points_per_stage:
            pts = pts[rng.choice(len(pts), max_points_per_stage, replace=False)]
        sampled[d] = pts

    combined = np.vstack(list(aligned_by_date.values()))
    mins, maxs = combined.min(axis=0), combined.max(axis=0)
    pad = 0.02
    n = len(dates)
    fig = plt.figure(figsize=(3.3 * n, 5.4 if annotation else 4.6))
    fig.patch.set_facecolor(_CHART_SURFACE)

    for i, d in enumerate(dates):
        ax = fig.add_subplot(1, n, i + 1, projection="3d")
        ax.set_facecolor(_CHART_SURFACE)
        for prev in dates[:i]:
            pp = sampled[prev]
            ax.scatter(pp[:, 0], pp[:, 1], pp[:, 2], s=2, c=_OVERLAY_PREVIOUS_COLOR,
                       alpha=0.35, linewidths=0, depthshade=False)
        cur = sampled[d]
        ax.scatter(cur[:, 0], cur[:, 1], cur[:, 2], s=3, c=_OVERLAY_CURRENT_COLOR,
                   alpha=0.6, linewidths=0, depthshade=False)
        ax.set_xlim(mins[0] - pad, maxs[0] + pad)
        ax.set_ylim(mins[1] - pad, maxs[1] + pad)
        ax.set_zlim(0.0, maxs[2] + pad)
        ax.set_box_aspect(((maxs[0] - mins[0]) + 2 * pad, (maxs[1] - mins[1]) + 2 * pad, maxs[2] + pad))
        ax.view_init(elev=18, azim=-60)
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_facecolor(_CHART_SURFACE)
        ax.tick_params(colors=_INK_MUTED, labelsize=6)
        ax.set_title(d, color=_INK_PRIMARY, fontsize=10)

    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=_OVERLAY_CURRENT_COLOR, label="This scan date"),
        plt.Line2D([], [], marker="o", linestyle="", color=_OVERLAY_PREVIOUS_COLOR, label="Earlier scan dates"),
    ]
    fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=8, labelcolor=_INK_SECONDARY)
    fig.suptitle(
        f"Plant_LR_{plant_id} — growth across scan dates  (axes in m, height measured from stem base)",
        color=_INK_PRIMARY, fontsize=13, x=0.02, ha="left",
    )
    if annotation:
        fig.text(
            0.02, 0.02, annotation, fontsize=7.5, family="monospace", color=_INK_PRIMARY,
            va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#ffffff", edgecolor="#cbd0bc", alpha=0.92),
        )
    fig.tight_layout(rect=(0, 0.2 if annotation else 0, 1, 0.92))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def generate_plant_overlap_images(
    stages: list[tuple[str, str, Path]],
    plant_ids: list[int],
    analysis_root: Path,
    output_dir: Path,
    intervals: list[GrowthInterval] | None = None,
    max_points_per_stage: int = 4000,
) -> list[Path]:
    """
    One PNG per plant: its stem+leaf points at every scan date, aligned at the stem
    base, as one panel per date on a shared scale (earlier dates ghosted in grey).
    When `intervals` is given, a stage-by-stage stem-height readout is added.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    stage_dates_sorted = sorted({d for _, d, _ in stages})
    intervals_by_plant: dict[str, list[GrowthInterval]] = {}
    for iv in intervals or []:
        intervals_by_plant.setdefault(iv.plant_id, []).append(iv)

    saved: list[Path] = []
    for plant_id in plant_ids:
        aligned = _plant_stage_points_aligned(plant_id, stage_dates_sorted, analysis_root)
        if not aligned:
            print(f"    [skip] Plant_LR_{plant_id}: no saved point clouds to overlay")
            continue
        annotation = _format_growth_annotation(f"Plant_LR_{plant_id}", intervals_by_plant)
        saved.append(
            _draw_plant_overlay_figure(
                plant_id, aligned, annotation, output_dir / f"Plant_LR_{plant_id}.png",
                max_points_per_stage=max_points_per_stage,
            )
        )
    return saved


# -----------------------------------------------------------------------------
# Single-plant growth report
# -----------------------------------------------------------------------------

_SINGLE_PLANT_METRICS: tuple[tuple[str, str, float, str], ...] = (
    # (attribute, panel title, display scale, unit)
    ("stem_length_m", "Stem length", 100.0, "cm"),
    ("total_leaf_length_m", "Total leaf length", 100.0, "cm"),
    ("n_leaves", "Leaf count", 1.0, "leaves"),
    ("mean_leaf_angle_deg", "Mean leaf angle from vertical", 1.0, "deg"),
)


def _style_axes(ax: Any) -> None:
    ax.set_facecolor(_CHART_SURFACE)
    ax.grid(axis="y", color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#c3c2b7")
    ax.tick_params(colors=_INK_MUTED, labelsize=8)


def _fmt_val(v: float, unit: str) -> str:
    return f"{v:.0f} {unit}" if unit in ("leaves", "deg") else f"{v:.1f} {unit}"


def generate_single_plant_report(
    records: list[GrowthStageRecord],
    stages: list[tuple[str, str, Path]],
    plant_number: int,
    analysis_root: Path,
    output_dir: Path,
) -> list[Path]:
    """
    Growth analysis for ONE plant across every scan date: its own summary and
    increments CSVs, a 2x2 trait dashboard, a per-interval growth chart, and the
    per-date point-cloud panels.
    """
    plant_id = f"Plant_LR_{plant_number}"
    recs = sorted((r for r in records if r.plant_id == plant_id), key=lambda r: r.days_from_first)
    if not recs:
        print(f"    [skip] single-plant report: no records for {plant_id}")
        return []
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    p = output_dir / f"{plant_id}_growth_summary.csv"
    export_growth_summary_csv(recs, p)
    saved.append(p)
    intervals = compute_growth_increments(recs)
    p = output_dir / f"{plant_id}_growth_increments.csv"
    export_growth_increments_csv(intervals, p)
    saved.append(p)

    days = [r.days_from_first for r in recs]
    dates = [r.stage_date for r in recs]
    tick_labels = [f"{d[5:]}\n(day {n})" for d, n in zip(dates, days)]

    # 2x2 dashboard: one line per trait, single series (title names it, no legend).
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    fig.patch.set_facecolor(_CHART_SURFACE)
    for ax, (attr, title, scale, unit) in zip(axes.flat, _SINGLE_PLANT_METRICS):
        ys = [getattr(r, attr) * scale for r in recs]
        _style_axes(ax)
        ax.plot(days, ys, color=_OVERLAY_CURRENT_COLOR, linewidth=2, marker="o", markersize=7,
                markeredgecolor=_CHART_SURFACE, markeredgewidth=2)
        for i in (0, len(ys) - 1):  # label first and last value only
            ax.annotate(_fmt_val(ys[i], unit), (days[i], ys[i]), textcoords="offset points",
                        xytext=(0, 9), ha="center", fontsize=8, color=_INK_PRIMARY)
        ax.set_xticks(days)
        ax.set_xticklabels(tick_labels, fontsize=7.5, color=_INK_SECONDARY)
        ax.set_ylabel(unit, color=_INK_SECONDARY, fontsize=9)
        ax.set_title(title, color=_INK_PRIMARY, fontsize=11, loc="left")
        lo, hi = min(ys), max(ys)
        span = (hi - lo) or max(abs(hi), 1.0)
        ax.set_ylim(min(0.0, lo) if attr != "mean_leaf_angle_deg" else lo - 0.15 * span, hi + 0.18 * span)
    fig.suptitle(f"{plant_id} — structural-trait growth, {dates[0]} to {dates[-1]}",
                 color=_INK_PRIMARY, fontsize=13, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = output_dir / f"{plant_id}_growth_dashboard.png"
    fig.savefig(p, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved.append(p)

    # Growth per interval: absolute gain (bars) + rate per day in the label.
    if intervals:
        panels = (
            ("stem_length_growth_m", "Stem length gained", 100.0, "cm"),
            ("leaf_length_growth_m", "Total leaf length gained", 100.0, "cm"),
            ("n_leaves_growth", "Leaves added", 1.0, "leaves"),
        )
        labels = [f"{iv.from_date[5:]} → {iv.to_date[5:]}\n({iv.days} d)" for iv in intervals]
        x = np.arange(len(intervals))
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
        fig.patch.set_facecolor(_CHART_SURFACE)
        for ax, (attr, title, scale, unit) in zip(axes, panels):
            ys = [getattr(iv, attr) * scale for iv in intervals]
            _style_axes(ax)
            ax.bar(x, ys, width=0.6, color=_OVERLAY_CURRENT_COLOR)
            ax.axhline(0, color="#c3c2b7", linewidth=1)
            for xi, yi, iv in zip(x, ys, intervals):
                rate = yi / iv.days if iv.days else 0.0
                txt = f"{yi:+.1f}\n{rate:+.2f}/d" if unit == "cm" else f"{yi:+.0f}\n{rate:+.2f}/d"
                ax.annotate(txt, (xi, yi), textcoords="offset points", xytext=(0, 4 if yi >= 0 else -22),
                            ha="center", fontsize=7.5, color=_INK_PRIMARY)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=7.5, color=_INK_SECONDARY)
            ax.set_ylabel(unit, color=_INK_SECONDARY, fontsize=9)
            ax.set_title(title, color=_INK_PRIMARY, fontsize=11, loc="left")
            lo, hi = min(ys + [0.0]), max(ys + [0.0])
            span = (hi - lo) or 1.0
            ax.set_ylim(lo - (0.25 * span if lo < 0 else 0), hi + 0.25 * span)
        fig.suptitle(f"{plant_id} — growth in each interval between scans", color=_INK_PRIMARY,
                     fontsize=13, x=0.02, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        p = output_dir / f"{plant_id}_growth_intervals.png"
        fig.savefig(p, dpi=160, facecolor=fig.get_facecolor())
        plt.close(fig)
        saved.append(p)

    aligned = _plant_stage_points_aligned(plant_number, sorted({d for _, d, _ in stages}), analysis_root)
    if aligned:
        ivs_by_plant = {plant_id: intervals}
        saved.append(
            _draw_plant_overlay_figure(
                plant_number, aligned, _format_growth_annotation(plant_id, ivs_by_plant),
                output_dir / f"{plant_id}_growth_overlay.png",
            )
        )
    return saved


def run_growth_analysis_cli(args: argparse.Namespace, cfg: PipelineConfig) -> None:
    root = args.growth_root or Path(__file__).resolve().parent
    stages = discover_growth_stages(root)
    if len(stages) < 2:
        raise SystemExit(
            f"Need at least 2 growth-stage folders (<date>pc_kinematic_calibration) under "
            f"{root}; found {len(stages)}."
        )
    print(f"[Growth] Discovered {len(stages)} stage(s):")
    for label, stage_date, plant_dir in stages:
        print(f"    {stage_date}  ({label})  ->  {plant_dir}")

    if args.plant_ids:
        plant_ids = [int(s) for s in args.plant_ids.split(",") if s.strip()]
    else:
        plant_ids = discover_common_plant_ids(stages)
    if not plant_ids:
        raise SystemExit("No Plant_LR_<id> ids found in common across all discovered stages.")
    print(f"[Growth] Tracking {len(plant_ids)} plant(s): {plant_ids}")

    out_root = args.growth_output_dir or (root / "growth_analysis")
    single_id = args.single_plant_id
    single_dir = out_root / "single_plant" / f"Plant_LR_{single_id}"

    if args.single_plant_only:
        records = run_growth_analysis(stages, [single_id], cfg, out_root)
        if not records:
            raise SystemExit(f"No growth records were produced for Plant_LR_{single_id}.")
        saved = generate_single_plant_report(records, stages, single_id, out_root, single_dir)
        print(f"[Growth] Wrote {len(saved)} single-plant file(s) to {single_dir}")
        return

    records = run_growth_analysis(stages, plant_ids, cfg, out_root)
    if not records:
        raise SystemExit(
            "No growth records were produced (every plant/stage run failed or was skipped; "
            "see the [skip] lines above for the reason)."
        )

    summary_csv = out_root / "growth_summary.csv"
    export_growth_summary_csv(records, summary_csv)
    print(f"[Growth] Wrote {summary_csv}")

    intervals = compute_growth_increments(records)
    increments_csv = out_root / "growth_increments.csv"
    export_growth_increments_csv(intervals, increments_csv)
    print(f"[Growth] Wrote {increments_csv}")

    graphs_dir = out_root / "output_images"
    saved = generate_growth_graphs(records, graphs_dir)
    print(f"[Growth] Wrote {len(saved)} growth graph(s) to {graphs_dir}")

    interval_chart = generate_growth_interval_chart(intervals, graphs_dir)
    print(f"[Growth] Wrote stage-interval chart to {interval_chart}")

    overlap_dir = graphs_dir / "plant_overlap"
    overlap_saved = generate_plant_overlap_images(stages, plant_ids, out_root, overlap_dir, intervals=intervals)
    print(f"[Growth] Wrote {len(overlap_saved)} plant overlap image(s) to {overlap_dir}")

    single_saved = generate_single_plant_report(records, stages, single_id, out_root, single_dir)
    print(f"[Growth] Wrote {len(single_saved)} single-plant file(s) to {single_dir}")


# =============================================================================
# CLI
# =============================================================================


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Plant segmentation from a CloudCompare .bin + IoU vs the same file's class labels."
        )
    )
    p.add_argument(
        "--bin",
        type=Path,
        default=DEFAULT_BIN,
        help="CloudCompare .bin with geometry + GT class clouds (default: LtR 11th plant)",
    )
    p.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional LAS for --skeleton_only mode (defaults to exporting XYZ from --bin)",
    )
    p.add_argument("--output_dir", type=Path, default=None)
    p.add_argument("--voxel_size", type=float, default=0.004)
    p.add_argument("--sor_neighbors", type=int, default=20)
    p.add_argument("--sor_std_ratio", type=float, default=2.0)
    p.add_argument("--ror_radius", type=float, default=0.012)
    p.add_argument("--ror_min_neighbors", type=int, default=8)
    p.add_argument("--graph_k", type=int, default=12)
    p.add_argument("--leaf_cluster_eps", type=float, default=0.028)
    p.add_argument("--leaf_cluster_min_points", type=int, default=25)
    p.add_argument("--dbscan_eps_nn_factor", type=float, default=2.5)
    p.add_argument("--dbscan_eps_voxel_factor", type=float, default=4.0)
    p.add_argument("--leaf_graph_k", type=int, default=18)
    p.add_argument("--leaf_graph_max_edge", type=float, default=0.075)
    p.add_argument("--leaf_planarity_min", type=float, default=0.18)
    p.add_argument("--leaf_split_min_cluster_size", type=int, default=3000)
    p.add_argument("--leaf_split_min_angle_deg", type=float, default=40.0)
    p.add_argument("--no_split_nearby_leaves", action="store_true")
    p.add_argument("--laplacian_iterations", type=int, default=35)
    p.add_argument("--feature_k", type=int, default=48)
    p.add_argument("--stem_score_threshold", type=float, default=None)
    p.add_argument("--min_leaf_component_size", type=int, default=50)
    p.add_argument("--no_region_growing", action="store_true")
    p.add_argument("--no_adaptive_dbscan", action="store_true")
    p.add_argument("--show_o3d_steps", action="store_true")
    p.add_argument("--skeleton_only", action="store_true")
    p.add_argument("--skip_iou", action="store_true")
    p.add_argument("--no_viewer", action="store_true")
    p.add_argument("--min_match_iou", type=float, default=0.05)
    p.add_argument(
        "--growth_analysis",
        action="store_true",
        help=(
            "Batch mode: treat every <date>pc_kinematic_calibration folder as a growth "
            "stage, run the pipeline on each Plant_LR_<id>.bin across stages, and write "
            "growth_summary.csv + growth comparison graphs instead of processing --bin."
        ),
    )
    p.add_argument(
        "--growth_root",
        type=Path,
        default=None,
        help="Folder to search for growth-stage subfolders (default: script directory).",
    )
    p.add_argument(
        "--plant_ids",
        type=str,
        default=None,
        help="Comma-separated Plant_LR ids to track (default: ids present in every stage).",
    )
    p.add_argument(
        "--single_plant_id",
        type=int,
        default=1,
        help="Plant_LR id for the separate single-plant growth report (default: 1).",
    )
    p.add_argument(
        "--single_plant_only",
        action="store_true",
        help="With --growth_analysis: process only --single_plant_id and write only its report.",
    )
    p.add_argument(
        "--growth_output_dir",
        type=Path,
        default=None,
        help="Where to write growth_summary.csv and output_images/ (default: <growth_root>/growth_analysis).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.growth_analysis:
        cfg = PipelineConfig()
        run_growth_analysis_cli(args, cfg)
        return
    # If the configured default .bin does not exist, try to discover any .bin
    # under the script directory before failing with an exception. This makes
    # running the script without explicit --bin more forgiving in this repo.
    if not args.bin or not args.bin.is_file():
        orig = args.bin
        search_root = Path(__file__).resolve().parent
        found = list(search_root.rglob("*.bin"))
        if found:
            args.bin = found[0]
            print(f"    Note: default .bin not found ({orig}); using: {args.bin}")
        else:
            raise FileNotFoundError(f"Plant .bin not found: {args.bin}")

    cfg_kwargs: dict[str, Any] = dict(
        sor_neighbors=args.sor_neighbors,
        sor_std_ratio=args.sor_std_ratio,
        ror_radius=args.ror_radius,
        ror_min_neighbors=args.ror_min_neighbors,
        voxel_size=args.voxel_size,
        graph_k=args.graph_k,
        leaf_cluster_eps=args.leaf_cluster_eps,
        leaf_cluster_min_points=args.leaf_cluster_min_points,
        dbscan_eps_voxel_factor=args.dbscan_eps_voxel_factor,
        dbscan_eps_nn_factor=args.dbscan_eps_nn_factor,
        leaf_graph_k=args.leaf_graph_k,
        leaf_graph_max_edge=args.leaf_graph_max_edge,
        leaf_planarity_min=args.leaf_planarity_min,
        leaf_split_min_angle_deg=args.leaf_split_min_angle_deg,
        leaf_split_min_cluster_size=args.leaf_split_min_cluster_size,
        split_nearby_leaves=not args.no_split_nearby_leaves,
        laplacian_iterations=args.laplacian_iterations,
        feature_k=args.feature_k,
        min_leaf_component_size=args.min_leaf_component_size,
        use_region_growing=not args.no_region_growing,
        use_adaptive_dbscan=not args.no_adaptive_dbscan,
    )
    if args.stem_score_threshold is not None:
        cfg_kwargs["stem_score_threshold"] = args.stem_score_threshold
    cfg = PipelineConfig(**cfg_kwargs)
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir

    if args.skeleton_only:
        # Skeleton path still expects a LAS-like file; export a temporary XYZ LAS/PLY
        # from the .bin when --input is not given.
        if args.input is not None and args.input.is_file():
            run_pipeline(
                args.input,
                cfg,
                show_o3d_steps=args.show_o3d_steps,
                show_pyvista=not args.no_viewer,
            )
            return
        fallback_input = _find_matching_geometry_input(args.bin)
        if fallback_input is not None:
            print(
                f"    Using matching geometry file for skeleton-only mode: {fallback_input}"
            )
            run_pipeline(
                fallback_input,
                cfg,
                show_o3d_steps=args.show_o3d_steps,
                show_pyvista=not args.no_viewer,
            )
            return
        try:
            xyz, _ = load_plant_from_bin(args.bin)
        except FileNotFoundError as exc:
            raise SystemExit(
                "CloudCompare is not installed and no matching LAS/PLY data was found. "
                "Use --input with a LAS/PLY file or install CloudCompare to export the .bin."
            ) from exc
        tmp_dir = args.bin.parent / "iou_evaluation"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_las = tmp_dir / f"{args.bin.stem}_geometry.las"
        _write_xyz_las(tmp_las, xyz)
        run_pipeline(
            tmp_las,
            cfg,
            show_o3d_steps=args.show_o3d_steps,
            show_pyvista=not args.no_viewer,
        )
        return

    if args.skip_iou:
        fallback_input = args.input if args.input is not None and args.input.is_file() else _find_matching_geometry_input(args.bin)
        if fallback_input is None:
            raise SystemExit(
                "--skip_iou requires either --input with a LAS/PLY file or a matching geometry file in the project."
            )
        print(f"    Skipping IoU evaluation; using geometry input: {fallback_input}")
        run_pipeline(
            fallback_input,
            cfg,
            show_o3d_steps=args.show_o3d_steps,
            show_pyvista=not args.no_viewer,
        )
        return

    out_dir = args.output_dir or (
        args.bin.parent / "iou_evaluation" / args.bin.stem
    )
    try:
        run_iou_evaluation(
            args.bin,
            cfg,
            out_dir,
            visualize=not args.no_viewer,
            min_match_iou=args.min_match_iou,
        )
    except FileNotFoundError as exc:
        if "CloudCompare not found" not in str(exc):
            raise
        fallback_input = args.input if args.input is not None and args.input.is_file() else _find_matching_geometry_input(args.bin)
        if fallback_input is None:
            raise SystemExit(
                "CloudCompare is not installed and no matching geometry file was found. "
                "Either install CloudCompare, pass --input with a LAS/PLY file, or run with --skeleton_only --skip_iou."
            ) from exc
        print(
            "CloudCompare is unavailable; continuing with skeleton-only processing using the local geometry file."
        )
        run_pipeline(
            fallback_input,
            cfg,
            show_o3d_steps=args.show_o3d_steps,
            show_pyvista=not args.no_viewer,
        )


def _write_xyz_las(path: Path, xyz: np.ndarray) -> None:
    """Write a minimal LAS containing XYZ only (for skeleton_only from .bin)."""
    header = laspy.LasHeader(point_format=3, version="1.2")
    header.offsets = np.min(xyz, axis=0)
    header.scales = np.array([0.0001, 0.0001, 0.0001])
    las = laspy.LasData(header)
    las.x = xyz[:, 0]
    las.y = xyz[:, 1]
    las.z = xyz[:, 2]
    path.parent.mkdir(parents=True, exist_ok=True)
    las.write(str(path))
    print(f"    Wrote temporary geometry LAS: {path}")


if __name__ == "__main__":
    main()
