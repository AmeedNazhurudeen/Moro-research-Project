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
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import laspy
import networkx as nx
import numpy as np
import open3d as o3d
import pyvista as pv
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors, kneighbors_graph

DEFAULT_BIN = (
    Path(__file__).resolve().parent
    / "manual segmented leaf file"
    / "LtR_10th_Plant_230621pc_kinematic_calibration.bin"
)

CLOUDCOMPARE_EXE = Path(r"C:\Program Files\CloudCompare\CloudCompare.exe")


def _find_cloudcompare_cmd() -> list[str] | None:
    """Locate a runnable CloudCompare CLI command on this machine."""
    if CLOUDCOMPARE_EXE.is_file():
        return [str(CLOUDCOMPARE_EXE)]
    on_path = shutil.which("CloudCompare") or shutil.which("cloudcompare")
    if on_path:
        return [on_path]
    if shutil.which("flatpak"):
        check = subprocess.run(
            ["flatpak", "info", "org.cloudcompare.CloudCompare"],
            capture_output=True,
            text=True,
            check=False,
        )
        if check.returncode == 0:
            return ["flatpak", "run", "org.cloudcompare.CloudCompare"]
    return None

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
    stem_radial_floor_factor: float = 0.85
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
    region_grow_max_turn_deg: float = 42.0
    region_grow_direction_momentum: float = 0.3
    crown_direction_max_turn_deg: float = 5.0
    crown_direction_pca_k: int = 12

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


def _principal_axis(points: np.ndarray) -> np.ndarray:
    """Dominant PCA direction of a point set, oriented to point +Z-ward."""
    if len(points) < 2:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    centered = points - points.mean(axis=0)
    try:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    axis = vt[0]
    return axis if axis[2] >= 0 else -axis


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

    Growth requires similarity in normals, curvature, linearity, and radial
    distance, PLUS directional continuity with the branch's own growth history.

    Point-wise similarity alone lets the flood-fill leak from the trunk onto a
    young, not-yet-unfurled leaf: right at its base such a leaf is thin, linear
    and close to the stem's radius (indistinguishable point-to-point from stem),
    and it only reveals itself by gradually curving away — a leak the per-step
    thresholds never notice because each individual hop is small even though the
    cumulative bend is large. Tracking a smoothed growth direction per branch and
    capping how sharply it may turn stops growth right where a leaf forks off,
    without needing the leaf to have flattened into an obviously planar blade yet.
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

    seed_idx = np.where(seed_mask)[0]
    seed_dir = _principal_axis(xyz[seed_idx])
    min_cos_turn = math.cos(math.radians(cfg.region_grow_max_turn_deg))
    momentum = cfg.region_grow_direction_momentum

    queue = list(seed_idx)
    visited = set(queue)
    direction: dict[int, np.ndarray] = {int(s): seed_dir for s in seed_idx}

    while queue:
        i = queue.pop()
        stem_mask[i] = True
        ri, ci, li = radial[i], curvature[i], linearity[i]
        ni = normals[i]
        dir_i = direction[i]
        for j in nn_idx[i]:
            j = int(j)
            if j in visited:
                continue
            if radial[j] > stem_radius:
                continue
            if planarity[j] >= cfg.leaf_planarity_min and planarity[j] > linearity[j]:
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
            step = xyz[j] - xyz[i]
            step_norm = float(np.linalg.norm(step))
            if step_norm > 1e-12:
                step_unit = step / step_norm
                cos_turn = float(np.dot(step_unit, dir_i))
                if abs(cos_turn) < min_cos_turn:
                    continue
                oriented_step = step_unit if cos_turn >= 0 else -step_unit
                new_dir = momentum * dir_i + (1.0 - momentum) * oriented_step
                new_norm = float(np.linalg.norm(new_dir))
                direction[j] = new_dir / new_norm if new_norm > 1e-12 else dir_i
            else:
                direction[j] = dir_i
            visited.add(j)
            queue.append(j)

    return stem_mask


def _refine_stem_mask(
    stem_mask: np.ndarray,
    radial: np.ndarray,
    planarity: np.ndarray,
    linearity: np.ndarray,
    stem_radius: float,
    cfg: PipelineConfig,
) -> np.ndarray:
    """
    Hard radial gate and leaf-like geometry rejection on stem candidates.

    A flat leaf surface (even one passing close behind the stem axis, e.g. an
    occluded/drooping leaf) has high planarity and low linearity — the opposite
    signature of a stem's cylindrical, axis-aligned surface — so leaf-likeness is
    judged by planarity dominating linearity, not by curvature (a flat leaf has
    LOW curvature too, so a curvature-only gate never rejects it).
    """
    refined = stem_mask.copy()
    refined &= radial <= stem_radius
    leaf_like = (planarity >= cfg.leaf_planarity_min) & (planarity > linearity)
    refined &= ~leaf_like
    return refined


def _reject_crown_direction_outliers(
    xyz: np.ndarray,
    stem_mask: np.ndarray,
    cfg: PipelineConfig,
) -> np.ndarray:
    """
    Drop crown-region "stem" points whose local geometry has already forked
    away from the trunk's own axis.
    """
    refined = stem_mask.copy()
    idx = np.where(stem_mask)[0]
    if len(idx) < 10:
        return refined

    z = xyz[:, 2]
    z0, z1 = float(z.min()), float(z.max())
    crown_z = z1 - cfg.crown_height_frac * (z1 - z0)

    trunk_idx = idx[xyz[idx, 2] < crown_z]
    crown_idx = idx[xyz[idx, 2] >= crown_z]
    if len(trunk_idx) < 5 or len(crown_idx) == 0:
        return refined

    trunk_dir = _principal_axis(xyz[trunk_idx])
    min_cos = math.cos(math.radians(cfg.crown_direction_max_turn_deg))

    k = min(cfg.crown_direction_pca_k, len(xyz) - 1)
    tree = cKDTree(xyz)
    _, nbrs = tree.query(xyz[crown_idx], k=k + 1)
    nbrs = np.atleast_2d(nbrs)

    for local_i, point_idx in enumerate(crown_idx):
        local_axis = _principal_axis(xyz[nbrs[local_i]])
        if abs(float(np.dot(local_axis, trunk_dir))) < min_cos:
            refined[point_idx] = False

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
        stem_mask, radial, pca.planarity, pca.linearity, stem_radius, cfg
    )
    stem_mask = _reject_crown_direction_outliers(xyz, stem_mask, cfg)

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


def _find_angle_gaps(angles: np.ndarray, min_gap_deg: float, max_gaps: int) -> list[float]:
    """
    Boundary angles (radians) of the widest empty azimuth arcs, each >= min_gap_deg.
    """
    if len(angles) < 2:
        return []
    sorted_a = np.sort(angles)
    wrapped = np.concatenate([sorted_a, sorted_a[:1] + 2.0 * np.pi])
    gap_widths = np.diff(wrapped)
    min_gap_rad = np.radians(min_gap_deg)
    candidates = [
        (float(w), float(((sorted_a[i] + w / 2.0 + np.pi) % (2.0 * np.pi)) - np.pi))
        for i, w in enumerate(gap_widths)
        if w >= min_gap_rad
    ]
    candidates.sort(key=lambda c: c[0], reverse=True)
    return [ang for _, ang in candidates[:max_gaps]]


def _split_by_angle_gaps(
    cluster: np.ndarray, angles: np.ndarray, boundaries: list[float]
) -> list[np.ndarray]:
    """Assign each point to the azimuth arc it falls in between consecutive gaps."""
    b = np.sort(np.asarray(boundaries, dtype=np.float64))
    rel_angles = (angles - b[0]) % (2.0 * np.pi)
    rel_bounds = (b - b[0]) % (2.0 * np.pi)
    seg_id = (np.searchsorted(rel_bounds, rel_angles, side="right") - 1) % len(b)
    return [cluster[seg_id == i] for i in range(len(b))]


def _split_cluster_by_stem_angle(
    cluster: np.ndarray,
    stem_xy: np.ndarray,
    cfg: PipelineConfig,
) -> list[np.ndarray]:
    """
    Split a merged leaf cluster only where a genuine angular gap separates two
    distinct azimuth lobes (as seen from the stem axis).
    """
    min_pts = cfg.leaf_cluster_min_points
    if len(cluster) < max(cfg.leaf_split_min_cluster_size, min_pts * 2):
        return [cluster]

    angles = np.arctan2(cluster[:, 1] - stem_xy[1], cluster[:, 0] - stem_xy[0])
    if _angular_span_deg(angles) < cfg.leaf_split_min_angle_deg:
        return [cluster]

    boundaries = _find_angle_gaps(
        angles, cfg.leaf_split_min_angle_deg * 0.6, cfg.leaf_split_max_k
    )
    if len(boundaries) < 2:
        return [cluster]

    parts = _split_by_angle_gaps(cluster, angles, boundaries)
    parts = [p for p in parts if len(p) >= min_pts]
    if len(parts) < 2:
        return [cluster]
    return parts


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

        parent = j_stem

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
    """Write one row per leaf: insertion height, angle, and geodesic length."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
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
                    i,
                    f"{height:.6f}",
                    f"{angle:.2f}",
                    f"{length:.6f}",
                ]
            )


def export_measurements_csv(measurements: Measurements, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value", "unit"])
        w.writerow(["stem_length", f"{measurements.stem_length_m:.6f}", "m"])
        w.writerow(["n_leaves", measurements.n_leaves, "count"])
        w.writerow(["total_skeleton_length", f"{measurements.total_skeleton_length_m:.6f}", "m"])
        for i, (L, h, a) in enumerate(
            zip(
                measurements.leaf_lengths_m,
                measurements.insertion_heights_m,
                measurements.leaf_angles_deg,
            ),
            start=1,
        ):
            w.writerow([f"leaf_{i}_length", f"{L:.6f}", "m"])
            w.writerow([f"leaf_{i}_insertion_height", f"{h:.6f}", "m"])
            w.writerow([f"leaf_{i}_angle_from_vertical", f"{a:.2f}", "deg"])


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

    existing = _indexed(list(export_dir.glob("*.asc")))
    if len(existing) >= 2:
        return [existing[i] for i in sorted(existing)]

    cc_cmd = _find_cloudcompare_cmd()
    if cc_cmd is None:
        raise FileNotFoundError(
            f"CloudCompare not found (checked {CLOUDCOMPARE_EXE}, PATH, and flatpak). "
            "Install CloudCompare or export the .bin clouds to ASC manually."
        )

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


def load_plant_from_bin(
    bin_path: Path,
    *,
    cache_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load plant XYZ + GT class labels from a single CloudCompare .bin.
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
            all_pts.append(pts)
            all_cls.append(cls_col.astype(np.int32))
            print(f"    mixed classes in {asc.name}: n={n:,}")
            continue
        else:
            cid = cloud_idx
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


def save_segmentation_image(
    xyz: np.ndarray,
    pred: np.ndarray,
    gt: np.ndarray,
    match_rows: list[MatchRow],
    binary: dict[str, float],
    mean_iou: float,
    out_path: Path,
    *,
    which: str = "prediction",
    window_size: tuple[int, int] = (1200, 1000),
    point_size: float = 3.0,
) -> Path:
    """
    Render a SINGLE-panel, publication-style image (like the reference
    screenshot): one color per leaf, stem in green, a floating "leaf_N" /
    "stem" label on each segment, and a title showing
    "Binary leaf IoU=...  Mean IoU=...". Saved to ``out_path`` (PNG) using an
    off-screen renderer, so no display / CloudCompare GUI is required.

    ``which`` selects which labeling to draw:
      - "prediction": your geometric segmentation, remapped onto the GT's
        leaf numbering wherever a match was found (unmatched predicted leaves
        get "pred_N" labels instead of "leaf_N").
      - "gt": the CloudCompare .bin ground-truth labels as-is.
    """
    if which not in ("prediction", "gt"):
        raise ValueError("which must be 'prediction' or 'gt'")

    if which == "gt":
        show_labels = gt
        def _name(cid: int) -> str:
            return "stem" if cid == 0 else f"leaf_{cid}"
    else:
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
        show_labels = remapped

        def _name(cid: int) -> str:
            if cid == 0:
                return "stem"
            if cid >= 100:
                return f"pred_{cid - 100}"
            return f"leaf_{cid}"

    origin = xyz.mean(axis=0)
    xyz_v, labels_v = _subsample(xyz, show_labels, max_pts=150_000)
    pts = xyz_v - origin

    cloud = pv.PolyData(pts)
    cloud["rgb"] = (labels_to_rgb(labels_v) * 255).astype(np.uint8)

    anchors, texts = _class_label_anchors(pts, labels_v, name_of=_name)

    plotter = pv.Plotter(off_screen=True, window_size=list(window_size))
    plotter.set_background("white")
    plotter.add_mesh(cloud, scalars="rgb", rgb=True, point_size=point_size, render_points_as_spheres=True)

    if len(texts) > 0:
        plotter.add_point_labels(
            anchors,
            texts,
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

    title = f"Binary leaf IoU={binary['leaf_iou']:.4f}    Mean IoU={mean_iou:.4f}"
    plotter.add_text(title, position="upper_edge", font_size=16, color="black")

    plotter.camera_position = "xz"  # front-on view; matches the reference screenshot orientation
    plotter.camera.zoom(1.15)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plotter.screenshot(str(out_path))
    plotter.close()
    print(f"    Saved segmentation image -> {out_path}")
    return out_path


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

    # Always save a static, viewable PNG (no display needed) — this is the
    # image you actually want to look at / share, independent of whether the
    # interactive PyVista window can be opened on this machine.
    save_segmentation_image(
        xyz, pred, gt, rows, binary, mean_iou,
        output_dir / "segmentation_prediction.png",
        which="prediction",
    )
    save_segmentation_image(
        xyz, pred, gt, rows, binary, mean_iou,
        output_dir / "segmentation_ground_truth.png",
        which="gt",
    )

    if visualize:
        print("[5] Viewer: CloudCompare .bin GT | Python prediction")
        visualize_gt_vs_prediction(xyz, pred, gt, rows, table)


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
    p.add_argument("--no_viewer", action="store_true")
    p.add_argument("--min_match_iou", type=float, default=0.05)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.bin.is_file():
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
        if args.input is not None and args.input.is_file():
            run_pipeline(
                args.input,
                cfg,
                show_o3d_steps=args.show_o3d_steps,
                show_pyvista=not args.no_viewer,
            )
            return
        xyz, _ = load_plant_from_bin(args.bin)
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

    out_dir = args.output_dir or (
        args.bin.parent / "iou_evaluation" / args.bin.stem
    )
    run_iou_evaluation(
        args.bin,
        cfg,
        out_dir,
        visualize=not args.no_viewer,
        min_match_iou=args.min_match_iou,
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