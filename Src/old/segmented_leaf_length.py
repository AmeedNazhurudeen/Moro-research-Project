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

Single-file example
--------------------
    python segmented_leaf_length.py --input "Archive/230621pc_kinematic_calibration/plant.las"

Batch example (process every .las under a folder, recursively)
----------------------------------------------------------------
    python segmented_leaf_length.py --batch_dir "Archive" --output_dir "batch_output"
    # only a subset of files:
    python segmented_leaf_length.py --batch_dir "Archive" --pattern "*12th*.las"
"""

from __future__ import annotations

import argparse
import csv
import math
import traceback
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import laspy
import networkx as nx
import numpy as np
import open3d as o3d
import pyvista as pv
from scipy.signal import savgol_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors, kneighbors_graph

DEFAULT_INPUT = (
    Path(__file__).resolve().parent
    / "Archive"
    / "230621pc_kinematic_calibration"
    / "LtR_12th_Plant_230621pc_kinematic_calibration.las"
)

# Root folder to scan in --batch_dir mode when none is given explicitly.
# Adjust this to match where your dated plant folders actually live.
DEFAULT_BATCH_DIR = Path(__file__).resolve().parent / "Archive"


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
    stem_radial_max: float = 0.035
    stem_radial_cap_factor: float = 1.5
    stem_radial_floor_factor: float = 0.85 #changed from 0.85 to 0.80
    use_adaptive_stem_radius: bool = True
    adaptive_stem_radius_sigma: float = 1.5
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


def load_point_cloud(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Load PLY / PCD / LAS / LAZ, centre at origin; return (xyz, rgb or None)."""
    path = Path(path)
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
        raise ValueError(f"Unsupported format: {suffix}")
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
# Step 11 – PyVista viewer (interactive) and off-screen snapshot
# =============================================================================


def _build_pipeline_actors(
    plotter: pv.Plotter,
    result: PipelineResult,
    prep: PreprocessResult,
) -> dict[str, Any]:
    """Shared actor-building logic for both the interactive viewer and snapshots."""
    actors: dict[str, Any] = {}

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

    paths = result.smoothed_leaf_paths
    if paths:
        colors = cluster_colors(len(paths))
        line_actors: list[Any] = []
        for i, path in enumerate(paths):
            if len(path) < 2:
                continue
            segments = [pv.Line(path[j], path[j + 1]) for j in range(len(path) - 1)]
            merged = segments[0]
            for seg in segments[1:]:
                merged = merged.merge(seg)
            line_actors.append(plotter.add_mesh(merged, color=tuple(colors[i]), line_width=5.0))
        if line_actors:
            actors["leaf_skel"] = line_actors

    _add_pts("junctions", result.leaf_skeleton.junctions, "magenta", size=10.0)
    _add_pts("tips", result.leaf_skeleton.tips, "cyan", size=10.0)
    _add_leaf_number_labels("leaf_labels", result.smoothed_leaf_paths)
    return actors


def pyvista_viewer(result: PipelineResult, prep: PreprocessResult) -> None:
    """
    Interactive viewer with keyboard layer toggles.

    Keys: 1=cloud  2=stem pts  3=leaf pts  4=stem skel  5=leaf skels
          6=junctions  7=tips  8=leaf labels  q=quit
    """
    plotter = pv.Plotter(window_size=(1400, 900), title="Plant skeleton")
    visible = {k: True for k in (
        "cloud", "stem_pts", "leaf_pts", "stem_skel", "leaf_skel",
        "junctions", "tips", "leaf_labels",
    )}
    actors = _build_pipeline_actors(plotter, result, prep)

    def _set_visibility(actor: Any, show: bool) -> None:
        if isinstance(actor, list):
            for a in actor:
                a.SetVisibility(show)
        else:
            actor.SetVisibility(show)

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


def save_pipeline_snapshot(
    result: PipelineResult,
    prep: PreprocessResult,
    out_path: Path,
    window_size: tuple[int, int] = (1400, 900),
) -> Path:
    """
    Render the same colored-leaves / green-stem / labeled scene as
    ``pyvista_viewer`` but off-screen, and save it as a PNG — so batch runs
    get a viewable image per plant with no interactive window and no
    display required.
    """
    plotter = pv.Plotter(off_screen=True, window_size=list(window_size))
    plotter.set_background("white")
    _build_pipeline_actors(plotter, result, prep)
    plotter.add_text(
        f"Leaves: {result.measurements.n_leaves}  |  "
        f"Stem length: {result.measurements.stem_length_m:.3f} m  |  "
        f"Total: {result.measurements.total_skeleton_length_m:.3f} m",
        position="upper_edge",
        font_size=13,
        color="black",
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plotter.screenshot(str(out_path))
    plotter.close()
    print(f"    Saved snapshot -> {out_path}")
    return out_path


# =============================================================================
# Full pipeline (single file)
# =============================================================================


def run_pipeline(
    input_path: Path,
    cfg: PipelineConfig,
    show_o3d_steps: bool = False,
    show_pyvista: bool = True,
    save_snapshot: bool = False,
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

    if save_snapshot:
        save_pipeline_snapshot(result, prep, cfg.output_dir / "snapshot.png")

    if show_pyvista:
        print("[11] Opening PyVista viewer (keys 1–7 toggle layers)")
        pyvista_viewer(result, prep)

    return result


# =============================================================================
# Batch processing (all input files under a folder)
# =============================================================================


def find_input_files(root: Path, pattern: str) -> list[Path]:
    """Recursively find files under root matching pattern, sorted for reproducibility."""
    if not root.is_dir():
        raise FileNotFoundError(f"Batch directory not found: {root}")
    files = sorted(root.rglob(pattern))
    return files


def batch_process(
    root: Path,
    cfg: PipelineConfig,
    pattern: str = "*.las",
    show_o3d_steps: bool = False,
    save_snapshot: bool = True,
) -> None:
    """
    Run the full pipeline on every file under ``root`` matching ``pattern``.

    Each file gets its own output subfolder (named after the file stem) under
    ``cfg.output_dir``. A file that fails (bad geometry, too few stem points,
    unreadable, etc.) is logged and skipped — it does not stop the batch.
    A ``batch_summary.csv`` with one row per file (or per error) is written
    at the end.
    """
    files = find_input_files(root, pattern)
    if not files:
        print(f"No files matching '{pattern}' found under {root}")
        return

    print(f"Found {len(files)} file(s) under {root} matching '{pattern}':")
    for f in files:
        print(f"  - {f.relative_to(root)}")

    base_out = cfg.output_dir
    summary_rows: list[dict[str, Any]] = []

    for i, f in enumerate(files, start=1):
        print(f"\n=== [{i}/{len(files)}] Processing {f.relative_to(root)} ===")
        out_dir = base_out / f.stem
        cfg_i = replace(cfg, output_dir=out_dir)
        try:
            result = run_pipeline(
                f,
                cfg_i,
                show_o3d_steps=show_o3d_steps,
                show_pyvista=False,       # never block batch runs on an interactive window
                save_snapshot=save_snapshot,
            )
            m = result.measurements
            summary_rows.append(
                {
                    "file": str(f.relative_to(root)),
                    "status": "ok",
                    "n_leaves": m.n_leaves,
                    "stem_length_m": f"{m.stem_length_m:.6f}",
                    "total_skeleton_length_m": f"{m.total_skeleton_length_m:.6f}",
                    "output_dir": str(out_dir),
                    "error": "",
                }
            )
        except Exception as exc:  # noqa: BLE001 - intentionally broad: one bad file must not kill the batch
            print(f"    FAILED: {exc}")
            traceback.print_exc()
            summary_rows.append(
                {
                    "file": str(f.relative_to(root)),
                    "status": "error",
                    "n_leaves": "",
                    "stem_length_m": "",
                    "total_skeleton_length_m": "",
                    "output_dir": str(out_dir),
                    "error": str(exc),
                }
            )

    base_out.mkdir(parents=True, exist_ok=True)
    summary_path = base_out / "batch_summary.csv"
    fieldnames = [
        "file", "status", "n_leaves", "stem_length_m",
        "total_skeleton_length_m", "output_dir", "error",
    ]
    with summary_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(summary_rows)

    n_ok = sum(1 for r in summary_rows if r["status"] == "ok")
    n_err = len(summary_rows) - n_ok
    print(f"\nBatch complete: {n_ok} succeeded, {n_err} failed.")
    print(f"Summary -> {summary_path}")


# =============================================================================
# CLI
# =============================================================================


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plant skeleton extraction pipeline")
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="PLY/PCD/LAS input (single-file mode)")
    p.add_argument(
        "--batch_dir",
        type=Path,
        default=None,
        help=(
            "Process every file matching --pattern found recursively under this "
            "directory instead of a single --input file. "
            f"If given with no value handling needed, defaults to: {DEFAULT_BATCH_DIR}"
        ),
    )
    p.add_argument(
        "--pattern",
        type=str,
        default="*.las",
        help="Glob pattern used in --batch_dir mode (e.g. '*12th*.las', '*.ply')",
    )
    p.add_argument(
        "--no_snapshot",
        action="store_true",
        help="Skip saving the off-screen PNG snapshot per plant (snapshot is saved by default in batch mode)",
    )
    p.add_argument("--output_dir", type=Path, default=None, help="Output directory")
    p.add_argument("--voxel_size", type=float, default=0.004)
    p.add_argument("--sor_neighbors", type=int, default=20)
    p.add_argument("--sor_std_ratio", type=float, default=2.0)
    p.add_argument("--ror_radius", type=float, default=0.012)
    p.add_argument("--ror_min_neighbors", type=int, default=8)
    p.add_argument("--graph_k", type=int, default=12)
    p.add_argument("--leaf_cluster_eps", type=float, default=0.028)
    p.add_argument("--leaf_cluster_min_points", type=int, default=25)
    p.add_argument(
        "--dbscan_eps_nn_factor",
        type=float,
        default=2.5,
        help="Adaptive DBSCAN eps multiplier on median NN distance (lower to split nearby leaves)",
    )
    p.add_argument(
        "--dbscan_eps_voxel_factor",
        type=float,
        default=4.0,
        help="Adaptive DBSCAN eps multiplier on voxel_size (raise to connect small/top leaves)",
    )
    p.add_argument(
        "--leaf_graph_k",
        type=int,
        default=18,
        help="k-NN degree for leaf midrib geodesic graph",
    )
    p.add_argument(
        "--leaf_graph_max_edge",
        type=float,
        default=0.075,
        help="Max edge length (m) in leaf midrib graph; increase for long/drooping leaves",
    )
    p.add_argument(
        "--leaf_planarity_min",
        type=float,
        default=0.18,
        help="Minimum planarity to classify a point as leaf",
    )
    p.add_argument(
        "--leaf_split_min_cluster_size",
        type=int,
        default=3000,
        help="Only split DBSCAN clusters larger than this (points) by stem angle",
    )
    p.add_argument(
        "--leaf_split_min_angle_deg",
        type=float,
        default=40.0,
        help="Minimum angular separation (deg) to split merged leaf clusters",
    )
    p.add_argument(
        "--no_split_nearby_leaves",
        action="store_true",
        help="Disable angular splitting of merged nearby leaf clusters",
    )
    p.add_argument("--laplacian_iterations", type=int, default=35)
    p.add_argument("--feature_k", type=int, default=48, help="Primary PCA neighbourhood size")
    p.add_argument("--stem_score_threshold", type=float, default=0.58)
    p.add_argument("--min_leaf_component_size", type=int, default=50)
    p.add_argument("--no_region_growing", action="store_true")
    p.add_argument("--no_adaptive_dbscan", action="store_true")
    p.add_argument("--show_o3d_steps", action="store_true", help="Open3D per-step windows (single-file mode only)")
    p.add_argument("--no_viewer", action="store_true", help="Skip PyVista interactive viewer (single-file mode)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    cfg = PipelineConfig(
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
        stem_score_threshold=args.stem_score_threshold,
        min_leaf_component_size=args.min_leaf_component_size,
        use_region_growing=not args.no_region_growing,
        use_adaptive_dbscan=not args.no_adaptive_dbscan,
    )

    # --- Batch mode: process every matching file under a folder ---------------
    if args.batch_dir is not None:
        batch_root = args.batch_dir
        if args.output_dir is not None:
            cfg.output_dir = args.output_dir
        else:
            cfg.output_dir = Path(__file__).resolve().parent / "batch_output"
        batch_process(
            batch_root,
            cfg,
            pattern=args.pattern,
            show_o3d_steps=args.show_o3d_steps,
            save_snapshot=not args.no_snapshot,
        )
        return

    # --- Single-file mode (original behaviour) ---------------------------------
    if not args.input.is_file():
        raise FileNotFoundError(f"Input not found: {args.input}")

    if args.output_dir is not None:
        cfg.output_dir = args.output_dir

    run_pipeline(
        args.input,
        cfg,
        show_o3d_steps=args.show_o3d_steps,
        show_pyvista=not args.no_viewer,
        save_snapshot=not args.no_snapshot,
    )


if __name__ == "__main__":
    main()
