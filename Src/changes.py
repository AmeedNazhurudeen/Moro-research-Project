#!/usr/bin/env python3
"""
changes.py — stem-instance detection and stem tracking across scan dates.

Handles the cases the per-file growth analysis in final_final_changes.py cannot:

  A. One small plant on an early date, two (or more) plants in the same crop on a
     later date: plants are identified by their *stem base position* in world
     coordinates (bases do not move between scans), not by file number.
  B. Several plants in one crop, one of them without a detectable stem: leaf
     material that is not connected to any stem is reported as its own component
     and classified (plant with occluded stem vs. leaf fragment / neighbour leaf),
     instead of silently breaking the time series.
  C. Several stems arising from ONE root (tillers): stems whose bases are within
     `same_root_dist` (3.5 cm) are grouped into one root group; bases 3.5-7 cm apart
     are reported as "close stems: tiller or 2nd plant" because geometry alone cannot
     separate a tiller from a second seedling; each stem is still measured separately.
  Matching runs from the last date backwards (late plants are large and well
  separated), after removing each date's registration shift, with two extra rules:
  plants do not shrink (an earlier stem much taller than its later self is not the
  same stem), and a weak stem candidate needs time-series support to count.

  D. Stem count changing over time (e.g. 3 stems at day 30, 2 at day 40): every
     stem is tracked across all dates; the script reports when a stem first
     appears ("emerged"), when it is missing for one date and comes back
     ("missed detection"), and when it disappears for good ("lost").

It only *imports* loaders from final_final_changes.py; that file is not modified.

Usage
-----
    python changes.py                       # all plants, all dates
    python changes.py --plant_ids 1,4,9     # restrict the per-plant figures
    python changes.py --output_dir changes.output

Outputs (default folder: changes.output/)
-------
    stem_instances.csv      one row per detected stem / stemless plant, per file, per date
    stemless_components.csv leaf material not attached to any stem
    file_categories.csv     per file + date: category (single / tillers / multiple plants / stemless)
    stem_tracks.csv         one row per tracked stem: position, height per date, status
    stem_events.csv         emerged / missed detection / lost events
    plant_file_mapping.csv  which file holds each tracked stem at each date
    date_offsets.csv        estimated XY registration shift of each date (removed before tracking)
    images/                 per-plant side views, per-plant stem timelines, row map, summary
"""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN
from sklearn.neighbors import radius_neighbors_graph

import final_final_changes as ffc  # loaders only; nothing in that file is changed

# -----------------------------------------------------------------------------
# Parameters
# -----------------------------------------------------------------------------


@dataclass
class StemConfig:
    voxel: float = 0.005               # downsampling for analysis (m)
    ground_cell: float = 0.10          # ground-height grid cell (m)
    ground_radius: float = 0.40        # neighbourhood for local ground height (m)
    base_slice_max: float = 0.08       # top of the base slice above ground (m)
    base_slice_min_top: float = 0.03   # ... never lower than this
    base_eps: float = 0.015            # DBSCAN eps for stem cross-sections (m)
    base_min_pts: int = 5
    slice_step: float = 0.02           # continuity check step (m)
    column_radius: float = 0.03        # radius followed up the stem (m)
    column_max_shift: float = 0.03     # max jump of the column centre per step (noise) (m)
    max_lean_deg: float = 30.0         # fitted column must be within this of vertical
    min_continuity: float = 0.7        # fraction of slices that must contain the stem
    stem_follow_max: float = 0.30      # follow a base stem up to this height (m)
    tiller_min_run: float = 0.14       # an upper-slice (tiller) column must run this far (m)
    upper_slice_height: float = 0.10   # slice above the base slice used to find tillers (m)
    dedupe_dist: float = 0.02          # traced columns closer than this = same stem
    min_stem_run: float = 0.15         # a base stem column must run at least this far (m)
    same_root_dist: float = 0.035      # bases closer than this share one root (tillers)
    close_plant_dist: float = 0.07     # 3.5-7 cm apart: tiller OR second plant (ambiguous)
    seedling_max_h: float = 0.12       # below this height a cloud is a seedling (m)
    seedling_eps: float = 0.03         # seedlings further apart than this are separate (m)
    graph_radius: float = 0.025        # point connectivity radius (m)
    min_component_pts: int = 150       # ignore smaller stemless components (noise)
    min_component_frac: float = 0.01   # ... or smaller than this fraction of the file
    min_stem_frac: float = 0.05        # a stem must own at least this fraction of the file
    confirmed_stem_frac: float = 0.12  # a 2nd stem owning less is only a "weak" candidate
    weak_confirm_dates: int = 3        # weak-only tracks need this many dates to count
    height_drop_frac: float = 0.30     # flag a tracked stem losing more than this share of height
    shrink_tolerance: float = 1.15     # earlier height may exceed the later one by 15 % (noise)
    shrink_penalty: float = 0.04       # matching cost added beyond that (m-equivalent)
    min_stem_height: float = 0.08      # ... and reach at least this height (m)
    ground_contact_h: float = 0.06     # stemless component touching ground -> plant
    stemless_min_height: float = 0.10  # a stemless *plant* is at least this tall (m)
    track_gate: float = 0.12           # max base movement between dates after offset correction (m)
    offset_search: float = 0.20        # neighbour radius when estimating a date's offset (m)
    track_max_gap: int = 1             # dates a stem may be missing and still re-link
    duplicate_dist: float = 0.03       # same stem seen in two files on one date
    site_radius: float = 0.15          # stems within this of a plant's position belong to its site (m)


# Palette (documented categorical order; first three validated all-pairs).
STEM_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
STEMLESS_COLOR = "#898781"
UNASSIGNED_COLOR = "#d6d5ce"
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
# Sequential blue for ordinal scan dates (light -> dark), steps 250..650.
DATE_RAMP = ("#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281")

# -----------------------------------------------------------------------------
# Data classes
# -----------------------------------------------------------------------------


@dataclass
class StemInstance:
    date: str
    file_id: str
    local_id: int                  # 1.. within this file/date
    kind: str                      # "stem" | "stemless_plant"
    base_xy: np.ndarray
    base_h: float                  # height of detected base above ground (m)
    height_m: float                # plant height of the points assigned to it (m)
    stem_column_m: float           # height up to which the stem column was followed (m)
    n_points: int
    root_group: int = 0
    detected_in_slice: str = "base"
    confidence: str = "confirmed"  # confirmed | weak | confirmed by time series
    owned_frac: float = 1.0        # fraction of the file's points assigned to it
    track_id: int = -1
    track_xy: np.ndarray | None = None  # base_xy corrected for the date's registration offset
    also_in_files: list[str] = field(default_factory=list)


@dataclass
class StemlessComponent:
    date: str
    file_id: str
    comp_id: int
    classification: str            # stemless_plant | leaf_fragment
    n_points: int
    min_h: float
    max_h: float
    centroid_xy: np.ndarray


@dataclass
class FileResult:
    date: str
    file_id: str
    points: np.ndarray             # downsampled xyz
    h: np.ndarray                  # height above ground per point
    labels: np.ndarray             # -1 unassigned, -2 stemless comp, k>=0 instance index
    instances: list[StemInstance]
    stemless: list[StemlessComponent]
    category: str
    ground_z: float


# -----------------------------------------------------------------------------
# Ground height
# -----------------------------------------------------------------------------


class GroundModel:
    """Low-percentile ground height on a regular XY grid, queried by local neighbourhood."""

    def __init__(self, xyz: np.ndarray, cell: float):
        ij = np.floor(xyz[:, :2] / cell).astype(np.int64)
        order = np.lexsort((ij[:, 1], ij[:, 0]))
        ij, z = ij[order], xyz[order, 2]
        change = np.any(np.diff(ij, axis=0) != 0, axis=1)
        starts = np.concatenate([[0], np.nonzero(change)[0] + 1])
        ends = np.concatenate([starts[1:], [len(z)]])
        self.centers = (ij[starts] + 0.5) * cell
        # 10th percentile, not the median: the July "ground only" files still contain
        # leftover plant material, which drags a median up by 10+ cm.
        self.z = np.array([np.percentile(z[s:e], 10) for s, e in zip(starts, ends)])
        self.tree = cKDTree(self.centers)

    def at(self, xy: np.ndarray, radius: float) -> float:
        idx = self.tree.query_ball_point(xy, radius)
        if not idx:
            _, j = self.tree.query(xy)
            return float(self.z[j])
        # low percentile across the neighbourhood: soil is locally flat, while cells
        # polluted by leftover plant material only ever read too high
        return float(np.percentile(self.z[idx], 20))


def load_ground(plant_dir: Path, cfg: StemConfig) -> GroundModel | None:
    ply = plant_dir / "ground_only_csf.ply"
    las = plant_dir / ffc._RL_SEGMENTED_DIR / "RL_no_plant_only_ground.las"
    if ply.is_file():
        xyz = np.asarray(o3d.io.read_point_cloud(str(ply)).points, dtype=np.float64)
    elif las.is_file():
        xyz = ffc.load_las_xyz_uncentered(las)
    else:
        return None
    return GroundModel(xyz, cfg.ground_cell)


# -----------------------------------------------------------------------------
# Stem detection inside one plant file
# -----------------------------------------------------------------------------


def _voxel(xyz: np.ndarray, size: float) -> np.ndarray:
    p = o3d.geometry.PointCloud()
    p.points = o3d.utility.Vector3dVector(xyz)
    return np.asarray(p.voxel_down_sample(size).points, dtype=np.float64)


def _follow_column(
    xy0: np.ndarray, h_start: float, h_stop: float, pts_xy: np.ndarray, h: np.ndarray, cfg: StemConfig,
    direction: int = 1,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """
    Follow a stem from (xy0, h_start) toward h_stop (direction +1 up, -1 down).

    Per 2 cm step the column centre is re-estimated from the points within
    `column_radius`; it may jump by `column_max_shift` (scan noise, leaf sheaths).
    Afterwards a straight line is fitted through the centres: a stem is near-vertical
    (lean <= max_lean_deg), a leaf leaves the stem at 30-90 deg and fails. A failed
    lean test returns continuity 0.
    Returns (continuity, furthest height reached, XY there, traced centres [x, y, h]).
    """
    n = max(1, int(np.ceil(abs(h_stop - h_start) / cfg.slice_step)))
    c = xy0.copy()
    hits, reach = 0, h_start
    misses_in_row = 0
    centres: list[tuple[float, float, float]] = []
    for k in range(n):
        lo = h_start + direction * k * cfg.slice_step
        lo, hi = (lo, lo + cfg.slice_step) if direction > 0 else (lo - cfg.slice_step, lo)
        m = (h >= lo) & (h < hi)
        found = False
        if m.any():
            q = pts_xy[m]
            sel = np.linalg.norm(q - c, axis=1) < cfg.column_radius
            if sel.sum() >= 2:
                new_c = np.median(q[sel], axis=0)
                if np.linalg.norm(new_c - c) <= cfg.column_max_shift:
                    c = new_c
                    found = True
        if found:
            hits += 1
            misses_in_row = 0
            reach = hi if direction > 0 else lo
            centres.append((c[0], c[1], 0.5 * (lo + hi)))
        else:
            misses_in_row += 1
            if misses_in_row >= 3:   # the column ended
                break
    a = np.array(centres) if centres else np.zeros((0, 3))
    if len(centres) >= 3:
        hz = a[:, 2] - a[:, 2].mean()
        if np.ptp(hz) > 0:
            slope = np.array([np.polyfit(hz, a[:, i], 1)[0] for i in (0, 1)])
            if np.degrees(np.arctan(np.linalg.norm(slope))) > cfg.max_lean_deg:
                return 0.0, reach, c, a
    # continuity over the stretch actually traced (a stem disappearing behind
    # leaves higher up is normal); the caller checks the run length separately
    steps = max(1, int(round(abs(reach - h_start) / cfg.slice_step)))
    return min(1.0, hits / steps), reach, c, a


def _same_column(a: np.ndarray, b: np.ndarray, tol: float) -> bool:
    """Two traced columns (rows x, y, h) describe the same stem if they coincide
    at the heights both of them reach."""
    if len(a) == 0 or len(b) == 0:
        return False
    lo, hi = max(a[:, 2].min(), b[:, 2].min()), min(a[:, 2].max(), b[:, 2].max())
    if hi < lo:
        return False
    hs = np.linspace(lo, hi, 5)
    ia = np.argsort(a[:, 2]); ib = np.argsort(b[:, 2])
    pa = np.column_stack([np.interp(hs, a[ia, 2], a[ia, i]) for i in (0, 1)])
    pb = np.column_stack([np.interp(hs, b[ib, 2], b[ib, i]) for i in (0, 1)])
    return bool(np.median(np.linalg.norm(pa - pb, axis=1)) < tol)


def _column_candidates(
    pts_xy: np.ndarray, h: np.ndarray, lo: float, hi: float, cfg: StemConfig
) -> list[tuple[np.ndarray, float]]:
    """Dense XY spots in the slice lo<=h<hi: (centre, lowest h) per candidate."""
    m = (h >= lo) & (h < hi)
    if m.sum() < cfg.base_min_pts:
        return []
    sxy, sh = pts_xy[m], h[m]
    lab = DBSCAN(eps=cfg.base_eps, min_samples=cfg.base_min_pts).fit_predict(sxy)
    out = []
    for k in set(lab) - {-1}:
        q, qh = sxy[lab == k], sh[lab == k]
        # A cluster can be one stem, two touching stems (tillers) or a stem plus the
        # leaf bases around it: take every dense core inside it as a candidate and let
        # the vertical-continuity test decide.
        sub = DBSCAN(eps=cfg.base_eps * 0.5, min_samples=cfg.base_min_pts).fit_predict(q)
        cores = [kk for kk in set(sub) - {-1}] or [None]
        for kk in cores:
            sel = np.ones(len(q), bool) if kk is None else sub == kk
            out.append((np.median(q[sel], axis=0), float(qh[sel].min())))
    return out


def _seedling_instances(pts: np.ndarray, h: np.ndarray, date: str, file_id: str, cfg: StemConfig):
    """Very small plants: every XY cluster is one seedling, base = its lowest points."""
    lab = DBSCAN(eps=cfg.seedling_eps, min_samples=3).fit_predict(pts[:, :2])
    if (lab >= 0).sum() == 0:
        lab = np.zeros(len(pts), int)
    insts, labels = [], np.full(len(pts), -1, dtype=np.int64)
    for k in sorted(set(lab) - {-1}, key=lambda k: -(lab == k).sum()):
        m = lab == k
        if m.sum() < max(10, 0.1 * len(pts)):
            continue
        idx = np.nonzero(m)[0]
        low = idx[h[idx] <= np.percentile(h[idx], 15)]
        labels[m] = len(insts)
        insts.append(StemInstance(date, file_id, len(insts) + 1, "seedling", pts[low, :2].mean(axis=0),
                                  float(h[idx].min()), float(np.percentile(h[idx], 98)),
                                  float(np.percentile(h[idx], 98)), int(m.sum())))
    return insts, labels


def analyse_file(
    xyz_world: np.ndarray, ground: GroundModel | None, date: str, file_id: str, cfg: StemConfig
) -> FileResult:
    pts = _voxel(xyz_world, cfg.voxel)
    centroid_xy = pts[:, :2].mean(axis=0)
    gz = ground.at(centroid_xy, cfg.ground_radius) if ground is not None else float(pts[:, 2].min())
    # The ground model gives the soil level; the plant's own lowest points give the
    # level its foot actually sits at (ridges, hilled rows, scan offsets). Use the
    # foot level when it is within 5 cm below / 20 cm above the soil model.
    p1 = float(np.percentile(pts[:, 2], 1))
    gz = gz + float(np.clip(p1 - gz, -0.05, 0.20))
    h = pts[:, 2] - gz
    pxy = pts[:, :2]
    plant_h = float(np.percentile(h, 98)) if len(h) else 0.0

    if plant_h < cfg.seedling_max_h:
        insts, labels = _seedling_instances(pts, h, date, file_id, cfg)
        cat = "single plant (seedling)" if len(insts) == 1 else (
            f"{len(insts)} separate seedlings" if insts else "no plant found")
        return FileResult(date, file_id, pts, h, labels, insts, [], cat, gz)

    base_top = float(np.clip(0.25 * plant_h, cfg.base_slice_min_top, cfg.base_slice_max))
    follow_to = float(min(cfg.stem_follow_max, 0.6 * plant_h))

    # 1. candidates in the base slice (stems) and a higher slice (tillers that
    #    separate from the main stem above the ground)
    cands: list[tuple[np.ndarray, float, str]] = [
        (c, hmin, "base") for c, hmin in _column_candidates(pxy, h, -0.03, base_top, cfg)
    ]
    up_lo, up_hi = base_top, base_top + cfg.upper_slice_height
    if plant_h > up_hi + cfg.tiller_min_run:
        cands += [(c, hmin, "upper") for c, hmin in _column_candidates(pxy, h, up_lo, up_hi, cfg)]

    # 2. keep only near-vertical, continuous columns that run far enough; dedupe on
    #    the traced column (several base candidates often snap onto one stem)
    min_run = min(cfg.min_stem_run, 0.5 * follow_to)
    stems: list[tuple[np.ndarray, float, float, str]] = []  # xy, base_h, column_top, slice
    paths: list[np.ndarray] = []
    for c, hmin, where in sorted(cands, key=lambda t: (t[2] != "base", t[1])):
        if where == "base":
            cont, top, _, path = _follow_column(c, max(hmin, -0.03), follow_to, pxy, h, cfg)
            if cont < cfg.min_continuity or top - max(hmin, -0.03) < min_run:
                continue
            if any(_same_column(path, q, cfg.dedupe_dist) for q in paths) or any(
                np.linalg.norm(c - s_[0]) < cfg.dedupe_dist * 0.5 for s_ in stems
            ):
                continue
            stems.append((c, hmin, top, where))
            paths.append(path)
        else:
            cont, top, _, up = _follow_column(c, hmin, hmin + cfg.tiller_min_run, pxy, h, cfg)
            if cont < cfg.min_continuity or top - hmin < cfg.tiller_min_run * 0.8:
                continue
            # trace it down: a tiller reaches the ground near an existing stem base
            _, bottom, c_low, down = _follow_column(c, hmin, -0.03, pxy, h, cfg, direction=-1)
            near = [s_ for s_ in stems if s_[3] == "base" and np.linalg.norm(c_low - s_[0]) < cfg.close_plant_dist]
            if not near or bottom > base_top + 0.04:
                continue
            path = np.vstack([down, up]) if len(down) else up
            if any(_same_column(path, q, cfg.dedupe_dist) for q in paths):
                continue
            stems.append((c_low, max(bottom, 0.0), top, where))
            paths.append(path)

    # 3. connectivity graph; components without a stem are reported separately
    n = len(pts)
    labels = np.full(n, -1, dtype=np.int64)
    instances: list[StemInstance] = []
    stemless: list[StemlessComponent] = []
    if n == 0:
        return FileResult(date, file_id, pts, h, labels, [], [], "empty", gz)
    G = radius_neighbors_graph(pts, cfg.graph_radius, mode="distance", include_self=False)
    n_comp, comp = connected_components(G, directed=False)

    # Assign every point to the stem it is geodesically closest to (along the plant
    # surface, not straight-line), starting from each stem's column near its base.
    # A "stem" that ends up owning almost nothing is not a real stem: drop it and
    # assign again.
    def _assign(stems_):
        lab_ = np.full(n, -1, dtype=np.int64)
        srcs, owners = [], []
        for k_, (c_, hmin_, _top, _w) in enumerate(stems_):
            m_ = (np.linalg.norm(pxy - c_, axis=1) < cfg.column_radius) & (h >= hmin_ - 0.01) & (h < hmin_ + 0.06)
            idx_ = np.nonzero(m_)[0]
            srcs.append(idx_)
            owners.append(np.full(len(idx_), k_))
        if not stems_ or not sum(len(x) for x in srcs):
            return lab_
        all_src = np.concatenate(srcs)
        owner = np.concatenate(owners)
        dist, _, src = dijkstra(G, directed=False, indices=all_src, min_only=True, return_predecessors=True)
        reach = np.isfinite(dist)
        src_owner = dict(zip(all_src.tolist(), owner.tolist()))
        lab_[reach] = [src_owner[int(x)] for x in src[reach]]
        return lab_

    for _ in range(3):
        labels = _assign(stems)
        min_own = max(cfg.min_component_pts, cfg.min_stem_frac * n)
        keep = [k for k in range(len(stems))
                if (labels == k).sum() >= min_own and np.percentile(h[labels == k], 98) >= cfg.min_stem_height]
        if len(keep) == len(stems):
            break
        stems = [stems[k] for k in keep]
    else:
        labels = _assign(stems)

    # stemless components
    comp_masks: list[np.ndarray] = []
    for k in range(n_comp):
        m = comp == k
        if (labels[m] >= 0).any() or m.sum() < max(cfg.min_component_pts, cfg.min_component_frac * n):
            continue
        mh = h[m]
        # A plant without a detectable stem touches the ground, is reasonably tall,
        # and its lowest points sit inside its own footprint (a plant spreads around
        # its foot). A neighbour's leaf hanging into the crop touches down at its tip,
        # i.e. at the edge of its footprint.
        idx = np.nonzero(m)[0]
        low = idx[mh <= np.percentile(mh, 10)]
        cxy = pxy[idx].mean(axis=0)
        spread = float(np.percentile(np.linalg.norm(pxy[idx] - cxy, axis=1), 90)) + 1e-6
        foot_inside = np.linalg.norm(pxy[low].mean(axis=0) - cxy) < 0.5 * spread
        is_plant = (mh.min() < cfg.ground_contact_h and mh.max() - mh.min() >= cfg.stemless_min_height
                    and foot_inside)
        cls = "stemless_plant" if is_plant else "leaf_fragment"
        cid = len(stemless) + 1
        stemless.append(
            StemlessComponent(date, file_id, cid, cls, int(m.sum()), float(mh.min()), float(mh.max()),
                              pxy[m].mean(axis=0))
        )
        labels[m] = -2
        comp_masks.append(m)

    # 4. instances (stems + stemless plants, which still need a time series)
    owned = [int((labels == k).sum()) for k in range(len(stems))]
    main_k = int(np.argmax(owned)) if owned else -1
    for k, (c, hmin, top, where) in enumerate(stems):
        m = labels == k
        frac = owned[k] / max(n, 1)
        conf = "confirmed" if (k == main_k or frac >= cfg.confirmed_stem_frac) else "weak"
        instances.append(
            StemInstance(date, file_id, k + 1, "stem", c, hmin,
                         float(np.percentile(h[m], 98)) if m.any() else top, top, owned[k],
                         detected_in_slice=where, confidence=conf, owned_frac=frac)
        )
    for comp_, cmask in zip(stemless, comp_masks):
        if comp_.classification != "stemless_plant":
            continue
        # virtual base: mean XY of the lowest 10 % of this component's points
        comp_pts = np.nonzero(cmask)[0]
        low = comp_pts[h[comp_pts] <= np.percentile(h[comp_pts], 10)]
        instances.append(
            StemInstance(date, file_id, len(instances) + 1, "stemless_plant", pxy[low].mean(axis=0),
                         comp_.min_h, comp_.max_h, 0.0, comp_.n_points)
        )

    # 5. root groups: stems whose bases are close share one root
    if instances:
        bxy = np.array([s.base_xy for s in instances])
        dmat = np.linalg.norm(bxy[:, None] - bxy[None], axis=2)
        _, groups = connected_components((dmat < cfg.same_root_dist).astype(np.int8), directed=False)
        for s, g in zip(instances, groups):
            s.root_group = int(g) + 1

    category = categorise(instances, stemless, cfg)
    return FileResult(date, file_id, pts, h, labels, instances, stemless, category, gz)


def categorise(instances: list[StemInstance], stemless: list[StemlessComponent], cfg: StemConfig) -> str:
    """
    Category labels (a file can carry several):
      single plant                      one stem
      tillers from one root             >=2 stems with bases < same_root_dist apart
      close stems: tiller or 2nd plant  bases same_root_dist..close_plant_dist apart --
                                        geometry alone cannot tell a tiller from a
                                        second seedling sown in the same spot
      N separate plants                 bases further apart than close_plant_dist
      plant(s) without detectable stem  ground-touching plant with no stem column
      leaf fragment(s) without stem     leaf material not connected to a stem
    """
    weak = [s for s in instances if s.confidence == "weak"]
    instances = [s for s in instances if s.confidence != "weak"]
    stems = [s for s in instances if s.kind != "stemless_plant"]
    stemless_plants = [s for s in instances if s.kind == "stemless_plant"]
    parts = []
    if not instances:
        parts.append("no stem found")
    elif len(stems) == 1 and not stemless_plants:
        parts.append("single plant")
    else:
        bxy = np.array([s.base_xy for s in instances])
        d = np.linalg.norm(bxy[:, None] - bxy[None], axis=2)
        iu = np.triu_indices(len(instances), 1)
        pair_d = d[iu]
        if (pair_d < cfg.same_root_dist).any():
            parts.append("tillers from one root")
        if ((pair_d >= cfg.same_root_dist) & (pair_d < cfg.close_plant_dist)).any():
            parts.append("close stems: tiller or 2nd plant")
        _, far_groups = connected_components((d < cfg.close_plant_dist).astype(np.int8), directed=False)
        n_far = len(set(far_groups))
        if n_far > 1:
            parts.append(f"{n_far} separate plants")
        if not parts:
            parts.append("single plant")
    if stemless_plants:
        parts.append(f"{len(stemless_plants)} plant(s) without detectable stem")
    if weak:
        parts.append(f"{len(weak)} weak stem candidate(s)")
    frags = sum(1 for c in stemless if c.classification == "leaf_fragment")
    if frags:
        parts.append(f"{frags} leaf fragment(s) without stem")
    return "; ".join(parts)


def confirm_by_time_series(results: list["FileResult"], tracks: list["Track"], cfg: StemConfig) -> int:
    """
    A weak stem candidate is real when the time series backs it up: the same track
    holds a confirmed stem on another date, or the weak stem itself is found at the
    same place on at least `weak_confirm_dates` dates (lower leaves of a neighbouring
    stem can persist for two scans, so two weak sightings are not enough).
    """
    good = set()
    for t in tracks:
        confs = [m.confidence for m in t.members.values()]
        if any(c == "confirmed" for c in confs) or len(t.members) >= cfg.weak_confirm_dates:
            good.add(t.track_id)
    n = 0
    for r in results:
        for s in r.instances:
            if s.confidence == "weak" and s.track_id in good:
                s.confidence = "confirmed by time series"
                n += 1
        r.category = categorise(r.instances, r.stemless, cfg)
    return n


# -----------------------------------------------------------------------------
# Tracking across dates (world coordinates, all files pooled)
# -----------------------------------------------------------------------------


@dataclass
class Track:
    track_id: int
    members: dict[str, StemInstance] = field(default_factory=dict)  # date -> instance

    @property
    def last_xy(self) -> np.ndarray:
        # mean of the (offset-corrected) positions seen so far: steadier than the last one
        return np.mean([m.track_xy for m in self.members.values()], axis=0)


dup_children: dict[int, list[StemInstance]] = {}


def merge_duplicates(insts: list[StemInstance], cfg: StemConfig) -> list[StemInstance]:
    """One stem visible in two neighbouring crops on the same date -> keep the larger."""
    insts = sorted(insts, key=lambda s: -s.n_points)
    kept: list[StemInstance] = []
    for s in insts:
        dup = next((k for k in kept if np.linalg.norm(k.track_xy - s.track_xy) < cfg.duplicate_dist), None)
        if dup is None:
            kept.append(s)
        else:
            dup.also_in_files.append(s.file_id)
            dup_children.setdefault(id(dup), []).append(s)
    return kept


def estimate_date_offsets(by_date: dict[str, list[StemInstance]], cfg: StemConfig) -> dict[str, np.ndarray]:
    """
    Scans of different dates are not perfectly co-registered (3-6 cm here). Estimate
    each date's XY shift relative to the last date from its stem bases: repeatedly
    pair every base with the nearest base of the reference date and take the median
    displacement (robust to stems that only exist on one of the two dates).
    """
    dates = sorted(by_date)
    ref = np.array([s.base_xy for s in by_date[dates[-1]] if s.confidence != "weak"])
    offsets = {dates[-1]: np.zeros(2)}
    for d in dates[:-1]:
        q = np.array([s.base_xy for s in by_date[d] if s.confidence != "weak"])
        off = np.zeros(2)
        if len(q) and len(ref):
            tree = cKDTree(ref)
            for _ in range(5):
                dist, idx = tree.query(q + off)
                m = dist < cfg.offset_search
                if m.sum() < 3:
                    break
                off = off + np.median(ref[idx[m]] - (q[m] + off), axis=0)
        offsets[d] = off
    return offsets


def track_stems(
    by_date: dict[str, list[StemInstance]], cfg: StemConfig
) -> tuple[list[Track], list[dict]]:
    dates = sorted(by_date)
    offsets = estimate_date_offsets(by_date, cfg)
    for d in dates:
        for s in by_date[d]:
            s.track_xy = s.base_xy + offsets[d]
    track_stems.offsets = offsets  # exposed for the CSV / plots
    tracks: list[Track] = []
    events: list[dict] = []
    # Match from the LAST date backwards: late plants are large and well separated,
    # and each earlier (smaller) plant sits at the base of its later self.
    for di, d in enumerate(reversed(dates)):
        cur = merge_duplicates(by_date[d], cfg)
        live = [t for t in tracks if _gap(t, d, dates) <= cfg.track_max_gap + 1]
        if live and cur:
            A = np.array([t.last_xy for t in live])
            B = np.array([s.track_xy for s in cur])
            cost = np.linalg.norm(A[:, None] - B[None], axis=2)
            # weak candidates must not take a track away from a real stem
            cost = cost + np.array([0.03 if s.confidence == "weak" else 0.0 for s in cur])[None, :]
            # Plants do not shrink. Matching runs backwards in time, so an earlier stem
            # that is clearly TALLER than the track's earliest (later-dated) height
            # cannot be the same stem: penalise it. This keeps two close stems from
            # swapping identities when their bases are only a few cm apart.
            h_track = np.array([t.members[min(t.members)].height_m for t in live])
            h_cur = np.array([s.height_m for s in cur])
            ratio = h_cur[None, :] / np.maximum(h_track[:, None], 0.05)
            cost = cost + np.where(ratio > cfg.shrink_tolerance,
                                   cfg.shrink_penalty + 0.1 * (ratio - cfg.shrink_tolerance), 0.0)
            big = 1e6
            cost_g = np.where(cost <= cfg.track_gate, cost, big)
            r, c = linear_sum_assignment(cost_g)
            matched_cur = set()
            for i, j in zip(r, c):
                if cost_g[i, j] >= big:
                    continue
                live[i].members[d] = cur[j]
                _set_track(cur[j], live[i].track_id)
                matched_cur.add(j)
            new = [s for j, s in enumerate(cur) if j not in matched_cur]
        else:
            new = cur
        for s in new:
            t = Track(len(tracks) + 1)
            t.members[d] = s
            _set_track(s, t.track_id)
            tracks.append(t)

    # events, read forward in time
    for t in tracks:
        present = [d in t.members for d in dates]
        idx = [i for i, p in enumerate(present) if p]
        first, last = idx[0], idx[-1]
        if first > 0:
            events.append(dict(track_id=t.track_id, date=dates[first], event="emerged / first detected",
                               detail=f"not found on {', '.join(dates[:first])}"))
        for i in range(first + 1, last):
            if not present[i]:
                events.append(dict(track_id=t.track_id, date=dates[i], event="missed detection",
                                   detail="stem absent on this date but present before and after"))
        if last < len(dates) - 1:
            events.append(dict(track_id=t.track_id, date=dates[last + 1], event="lost",
                               detail=f"last seen {dates[last]}; absent on {', '.join(dates[last + 1:])}"))
        ds = sorted(t.members)
        for a, b in zip(ds, ds[1:]):
            ha, hb = t.members[a].height_m, t.members[b].height_m
            if ha > 0.10 and hb < (1 - cfg.height_drop_frac) * ha:
                events.append(dict(track_id=t.track_id, date=b, event="height drop (check)",
                                   detail=f"{ha * 100:.0f} cm on {a} -> {hb * 100:.0f} cm: partial detection "
                                          f"or wrong match; plants do not shrink"))
        kinds = {t.members[d].kind for d in t.members}
        if "stemless_plant" in kinds and kinds - {"stemless_plant"}:
            bad = [d for d in sorted(t.members) if t.members[d].kind == "stemless_plant"]
            events.append(dict(track_id=t.track_id, date=bad[0], event="stem not detected",
                               detail=f"plant present but stem missing on {', '.join(bad)}"))
    return tracks, events


def _set_track(s: StemInstance, tid: int) -> None:
    s.track_id = tid
    for dup in dup_children.get(id(s), []):
        dup.track_id = tid


def _gap(t: Track, d: str, dates: list[str]) -> int:
    """How many dates lie between date d and the track's nearest (later) member."""
    nearest = min(t.members)
    return dates.index(nearest) - dates.index(d)


# -----------------------------------------------------------------------------
# Output: CSV
# -----------------------------------------------------------------------------


def write_csvs(results: list[FileResult], tracks: list[Track], events: list[dict], dates: list[str], out: Path):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "stem_instances.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "file", "local_id", "kind", "track_id", "root_group", "base_x", "base_y",
                    "base_h_m", "height_m", "stem_column_m", "n_points", "owned_fraction", "confidence",
                    "detected_in_slice", "also_in_files"])
        for r in results:
            for s in r.instances:
                w.writerow([s.date, s.file_id, s.local_id, s.kind, s.track_id, s.root_group,
                            f"{s.base_xy[0]:.3f}", f"{s.base_xy[1]:.3f}", f"{s.base_h:.3f}",
                            f"{s.height_m:.3f}", f"{s.stem_column_m:.3f}", s.n_points,
                            f"{s.owned_frac:.3f}", s.confidence, s.detected_in_slice, ";".join(s.also_in_files)])
    with (out / "stemless_components.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "file", "component", "classification", "n_points", "min_h_m", "max_h_m",
                    "centroid_x", "centroid_y"])
        for r in results:
            for c in r.stemless:
                w.writerow([c.date, c.file_id, c.comp_id, c.classification, c.n_points, f"{c.min_h:.3f}",
                            f"{c.max_h:.3f}", f"{c.centroid_xy[0]:.3f}", f"{c.centroid_xy[1]:.3f}"])
    with (out / "file_categories.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "date", "n_stems", "n_weak_stem_candidates", "n_stemless_plants", "n_root_groups", "category"])
        for r in sorted(results, key=lambda r: (_file_num(r.file_id), r.date)):
            w.writerow([r.file_id, r.date,
                        sum(s.kind != "stemless_plant" and s.confidence != "weak" for s in r.instances),
                        sum(s.confidence == "weak" for s in r.instances),
                        sum(s.kind == "stemless_plant" for s in r.instances),
                        len({s.root_group for s in r.instances}), r.category])
    with (out / "stem_tracks.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["track_id", "base_x", "base_y", "n_dates", "status"]
                   + [f"height_m_{d}" for d in dates] + [f"file_{d}" for d in dates])
        for t in tracks:
            xy = np.mean([s.base_xy for s in t.members.values()], axis=0)
            w.writerow([t.track_id, f"{xy[0]:.3f}", f"{xy[1]:.3f}", len(t.members), track_status(t, dates)]
                       + [f"{t.members[d].height_m:.3f}" if d in t.members else "" for d in dates]
                       + [t.members[d].file_id if d in t.members else "" for d in dates])
    with (out / "stem_events.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["track_id", "date", "event", "detail"])
        w.writeheader()
        for e in sorted(events, key=lambda e: (e["track_id"], e["date"])):
            w.writerow(e)
    offs = getattr(track_stems, "offsets", {})
    with (out / "date_offsets.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "offset_x_cm", "offset_y_cm", "note"])
        for d in dates:
            o = offs.get(d, np.zeros(2))
            w.writerow([d, f"{o[0] * 100:.1f}", f"{o[1] * 100:.1f}",
                        "reference" if d == dates[-1] else "shift applied to this date's bases before tracking"])
    # file-number mapping: which file on each date holds the stem that is in file X later
    with (out / "plant_file_mapping.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file_on_last_date", "track_id"] + [f"file_{d}" for d in dates])
        last = dates[-1]
        for t in sorted(tracks, key=lambda t: _file_num(t.members[last].file_id) if last in t.members else 999):
            w.writerow([t.members[last].file_id if last in t.members else "", t.track_id]
                       + [t.members[d].file_id if d in t.members else "" for d in dates])


def track_status(t: Track, dates: list[str]) -> str:
    present = [d in t.members for d in dates]
    if all(present):
        return "complete"
    idx = [i for i, p in enumerate(present) if p]
    if idx[-1] < len(dates) - 1:
        return "lost"
    if idx[0] > 0 and all(present[idx[0]:]):
        return "emerged later"
    return "gap"


def _file_num(file_id: str) -> int:
    m = re.search(r"(\d+)$", file_id)
    return int(m.group(1)) if m else 0


# -----------------------------------------------------------------------------
# Output: images
# -----------------------------------------------------------------------------


def _row_axis(results: list[FileResult]) -> tuple[np.ndarray, np.ndarray]:
    """Unit vector along the planting row (PCA of all base positions) and its origin."""
    xy = np.array([s.base_xy for r in results for s in r.instances])
    c = xy.mean(axis=0)
    _, _, vt = np.linalg.svd(xy - c, full_matrices=False)
    return vt[0], c


def _style(ax):
    ax.set_facecolor(SURFACE)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, labelsize=7)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_file_side_views(file_id: str, res_by_date: dict[str, FileResult], dates: list[str],
                         axis: np.ndarray, origin: np.ndarray, out: Path, colors: dict[int, str]) -> Path:
    """Side view (distance along row vs height) per date, coloured by tracked stem."""
    n = len(dates)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 5.2), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    axes = np.atleast_1d(axes)
    all_u, all_h = [], []
    for r in res_by_date.values():
        all_u.append((r.points[:, :2] - origin) @ axis)
        all_h.append(r.h)
    if all_u:
        u_all, h_all = np.concatenate(all_u), np.concatenate(all_h)
        ulo, uhi = np.percentile(u_all, 0.5), np.percentile(u_all, 99.5)
        hmax = max(0.1, np.percentile(h_all, 99.8))
    else:
        ulo, uhi, hmax = -0.3, 0.3, 1.0
    rng = np.random.default_rng(0)
    for ax, d in zip(axes, dates):
        _style(ax)
        r = res_by_date.get(d)
        ax.set_title(d + (f"  ({r.file_id.replace('Plant_LR_', 'file #')})" if r is not None else ""),
                     fontsize=10, color=INK)
        if r is None:
            ax.text(0.5, 0.5, "no plant detected\nat this position", transform=ax.transAxes, ha="center", color=MUTED)
            continue
        idx = np.arange(len(r.points))
        if len(idx) > 15000:
            idx = rng.choice(idx, 15000, replace=False)
        u = (r.points[idx, :2] - origin) @ axis
        lab = r.labels[idx]
        stem_k = {i: s for i, s in enumerate(r.instances) if s.kind != "stemless_plant"}
        ax.scatter(u[lab == -1], r.h[idx][lab == -1], s=1, c=UNASSIGNED_COLOR, linewidths=0)
        ax.scatter(u[lab == -2], r.h[idx][lab == -2], s=1.5, c=STEMLESS_COLOR, linewidths=0)
        for k, s in stem_k.items():
            m = lab == k
            ax.scatter(u[m], r.h[idx][m], s=1.5, c=colors.get(s.track_id, MUTED), linewidths=0)
        order = sorted(range(len(r.instances)), key=lambda k: float((r.instances[k].base_xy - origin) @ axis))
        for rank, k in enumerate(order):
            s = r.instances[k]
            bu = float((s.base_xy - origin) @ axis)
            col = colors.get(s.track_id, MUTED) if s.kind != "stemless_plant" else STEMLESS_COLOR
            ax.plot([bu], [max(s.base_h, 0)], marker="^", ms=8, color=col, mec=SURFACE, mew=1.5)
            lbl = f"T{s.track_id}" + ("*" if s.kind == "stemless_plant" else "") + ("?" if s.confidence == "weak" else "")
            ax.annotate(lbl, (bu, max(s.base_h, 0)), xytext=(0, -13 - 9 * (rank % 2)), textcoords="offset points",
                        ha="center", fontsize=7, color=INK)
        ax.set_xlim(ulo - 0.03, uhi + 0.03)
        ax.set_ylim(-0.05, hmax * 1.05)
        ax.set_xlabel("along row (m)", fontsize=7, color=INK2)
        cat = r.category.replace("; ", "\n")
        ax.text(0.02, 0.98, cat, transform=ax.transAxes, va="top", fontsize=6.8, color=INK,
                bbox=dict(boxstyle="round,pad=0.3", fc="#ffffff", ec="#cbd0bc", alpha=0.9))
    axes[0].set_ylabel("height above ground (m)", fontsize=8, color=INK2)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=f"T{t}") for t, c in list(colors.items())[:4]]
    handles += [plt.Line2D([], [], marker="o", ls="", color=STEMLESS_COLOR, label="no stem (* = stemless plant)"),
                plt.Line2D([], [], marker="^", ls="", color=INK2, label="detected base (T = track id, ? = weak)")]
    fig.legend(handles=handles, loc="upper right", ncol=len(handles), frameon=False, fontsize=7.5)
    fig.suptitle(f"{file_id} — stem instances per scan date", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p = out / f"{file_id}_side_views.png"
    fig.savefig(p, dpi=140, facecolor=SURFACE)
    plt.close(fig)
    return p


def plot_file_timeline(file_id: str, res_by_date: dict[str, FileResult], tracks: list[Track],
                       events: list[dict], dates: list[str], out: Path, tids: list[int],
                       colors: dict[int, str]) -> Path:
    """Height per tracked stem over time for the stems at this plant's site + stem counts."""
    tmap = {t.track_id: t for t in tracks}
    day0 = np.datetime64(dates[0])
    days = {d: int((np.datetime64(d) - day0).astype(int)) for d in dates}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw=dict(width_ratios=[2.2, 1]))
    fig.patch.set_facecolor(SURFACE)
    _style(ax1)
    _style(ax2)
    for i, tid in enumerate(tids):
        t = tmap[tid]
        ds = sorted(t.members)
        col = colors.get(tid, MUTED)
        xs = [days[d] for d in ds]
        ys = [t.members[d].height_m * 100 for d in ds]
        ax1.plot(xs, ys, color=col, lw=2, marker="o", ms=6, mec=SURFACE, mew=1.5, label=f"T{tid}")
        for d in ds:
            if t.members[d].kind == "stemless_plant":
                ax1.plot(days[d], t.members[d].height_m * 100, marker="o", ms=11, mfc="none", mec=STEMLESS_COLOR, mew=1.5)
            if t.members[d].file_id != file_id:
                ax1.annotate(t.members[d].file_id.replace("Plant_LR_", "#"), (days[d], t.members[d].height_m * 100),
                             xytext=(4, 4), textcoords="offset points", fontsize=6.5, color=INK2)
        ax1.annotate(f"T{tid}", (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                     fontsize=8, color=INK, va="center")
        for e in events:
            if e["track_id"] != tid:
                continue
            x = days[e["date"]]
            if e["event"] == "lost":
                ax1.plot(x, 0, marker="x", ms=9, mew=2, color=col)
            elif e["event"] == "missed detection":
                ax1.axvline(x, color=col, lw=1, ls=":")
    ax1.set_xticks([days[d] for d in dates])
    ax1.set_xticklabels([f"{d[5:]}\n(day {days[d]})" for d in dates], fontsize=7, color=INK2)
    ax1.set_ylabel("height (cm)", fontsize=8, color=INK2)
    ax1.set_title("Height of each tracked stem", loc="left", fontsize=10, color=INK)
    if tids:
        ax1.legend(fontsize=7, frameon=False, ncol=min(6, len(tids)), loc="upper center",
                   bbox_to_anchor=(0.5, -0.14))
    ax1.text(1.0, 1.02, "x = stem lost   grey ring = no stem detected   : = missed that date   #n = other file",
             transform=ax1.transAxes, ha="right", va="bottom", fontsize=6.5, color=MUTED)

    site = set(tids)

    def _cnt(d, pred):
        return sum(pred(s) for s in res_by_date[d].instances if s.track_id in site) if d in res_by_date else 0
    ns = [_cnt(d, lambda s: s.kind != "stemless_plant" and s.confidence != "weak") for d in dates]
    nl = [_cnt(d, lambda s: s.kind == "stemless_plant") for d in dates]
    nw = [_cnt(d, lambda s: s.confidence == "weak") for d in dates]
    x = np.arange(len(dates))
    ax2.bar(x, ns, color=STEM_COLORS[0], width=0.6, label="stems")
    ax2.bar(x, nl, bottom=ns, color=STEMLESS_COLOR, width=0.6, label="plants without stem")
    ax2.bar(x, nw, bottom=np.add(ns, nl), color=UNASSIGNED_COLOR, width=0.6, label="weak stem candidates")
    for xi, a, b, c_ in zip(x, ns, nl, nw):
        ax2.text(xi, a + b + c_ + 0.05, f"{a}" + (f"+{b}" if b else "") + (f" (+{c_}?)" if c_ else ""),
                 ha="center", fontsize=8, color=INK)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{d[5:]}\n" + (res_by_date[d].file_id.replace("Plant_LR_", "file #") if d in res_by_date else "-")
                         for d in dates], fontsize=7, color=INK2)
    ax2.set_ylim(0, max(1, max(a + b + c_ for a, b, c_ in zip(ns, nl, nw))) + 1)
    ax2.yaxis.get_major_locator().set_params(integer=True)
    ax2.set_title("Stems at this plant position", loc="left", fontsize=10, color=INK)
    ax2.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    fig.suptitle(f"{file_id} — stem tracking over time", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    p = out / f"{file_id}_timeline.png"
    fig.savefig(p, dpi=140, facecolor=SURFACE)
    plt.close(fig)
    return p


def plot_row_map(results: list[FileResult], tracks: list[Track], dates: list[str], out: Path) -> Path:
    """Top-down map of every detected base, coloured by date, linked per track."""
    axis, origin = _row_axis(results)
    perp = np.array([-axis[1], axis[0]])
    fig, ax = plt.subplots(figsize=(16, 4.8))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    for t in tracks:
        ds = sorted(t.members)
        u = [float((t.members[d].track_xy - origin) @ axis) for d in ds]
        v = [float((t.members[d].track_xy - origin) @ perp) * 100 for d in ds]
        ax.plot(u, v, color="#c3c2b7", lw=1, zorder=1)
    for i, d in enumerate(dates):
        pts = [(s, r) for r in results if r.date == d for s in r.instances]
        if not pts:
            continue
        u = [float((s.track_xy - origin) @ axis) for s, _ in pts]
        v = [float((s.track_xy - origin) @ perp) * 100 for s, _ in pts]
        stemless = [s.kind == "stemless_plant" for s, _ in pts]
        col = DATE_RAMP[i % len(DATE_RAMP)]
        ax.scatter([a for a, sl in zip(u, stemless) if not sl], [b for b, sl in zip(v, stemless) if not sl],
                   s=36, color=col, edgecolor=SURFACE, linewidths=1.2, zorder=2 + i, label=d)
        ax.scatter([a for a, sl in zip(u, stemless) if sl], [b for b, sl in zip(v, stemless) if sl],
                   s=60, facecolor="none", edgecolor=col, linewidths=1.6, zorder=2 + i)
    for t in tracks:
        last = max(t.members)
        s = t.members[last]
        ax.annotate(f"T{t.track_id}", ((s.track_xy - origin) @ axis, (s.track_xy - origin) @ perp * 100),
                    xytext=(0, 8), textcoords="offset points", ha="center", fontsize=6.5, color=INK2)
    ax.set_xlabel("position along row (m)", fontsize=8, color=INK2)
    ax.set_ylabel("across row (cm)", fontsize=8, color=INK2)
    ax.set_title("Stem bases, all dates, corrected for each date's registration offset "
                 "(grey lines join one tracked stem; open ring = plant without stem)", loc="left", fontsize=10, color=INK)
    ax.legend(title="scan date", fontsize=7.5, title_fontsize=7.5, frameon=False, loc="upper right", ncol=len(dates))
    fig.tight_layout()
    p = out / "row_map_stem_bases.png"
    fig.savefig(p, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return p


def plot_summary(results: list[FileResult], tracks: list[Track], dates: list[str], out: Path) -> Path:
    """Counts per date: stems, stemless plants, files with tillers / multiple plants; track status."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[1.6, 1]))
    fig.patch.set_facecolor(SURFACE)
    _style(ax1)
    _style(ax2)
    cats = ("single plant", "tillers from one root", "separate plants", "without detectable stem")
    x = np.arange(len(dates))
    w = 0.8 / len(cats)
    for i, c in enumerate(cats):
        ys = [sum(c in r.category for r in results if r.date == d) for d in dates]
        bars = ax1.bar(x + (i - (len(cats) - 1) / 2) * w, ys, width=w * 0.92, color=STEM_COLORS[i], label=c)
        for b, y in zip(bars, ys):
            if y:
                ax1.text(b.get_x() + b.get_width() / 2, y + 0.1, str(y), ha="center", fontsize=7, color=INK)
    ax1.set_xticks(x)
    ax1.set_xticklabels(dates, fontsize=8, color=INK2)
    ax1.set_ylabel("files", fontsize=8, color=INK2)
    ax1.set_title("Files per category and scan date", loc="left", fontsize=10, color=INK)
    ax1.legend(fontsize=7.5, frameon=False)
    status = [track_status(t, dates) for t in tracks]
    labels = ["complete", "emerged later", "gap", "lost"]
    counts = [status.count(s) for s in labels]
    ax2.barh(labels, counts, color=STEM_COLORS[0], height=0.55)
    for i, cnt in enumerate(counts):
        ax2.text(cnt + 0.2, i, str(cnt), va="center", fontsize=8, color=INK)
    ax2.invert_yaxis()
    ax2.set_title(f"Tracked stems by status ({len(tracks)} total)", loc="left", fontsize=10, color=INK)
    ax2.tick_params(axis="y", labelsize=8, colors=INK2)
    fig.tight_layout()
    p = out / "summary_categories.png"
    fig.savefig(p, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return p


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def plant_site_files(
    fid: str, results: list[FileResult], dates: list[str], cfg: StemConfig
) -> tuple[dict[str, FileResult], list[int]]:
    """
    The plant in file `fid` (numbering of the last date) is a *site* in the field.
    On every date pick the file that holds the stems at that site -- file numbers
    differ between dates (2023-06-01 has 27 seedling files) -- and return the
    tracks found there, main track first.
    """
    last = [r for r in results if r.date == dates[-1] and r.file_id == fid]
    site_pts = [s.track_xy for r in last for s in r.instances if s.confidence != "weak"]
    if not site_pts:
        site_pts = [s.track_xy for r in results if r.file_id == fid and r.date != dates[0] for s in r.instances]
    if not site_pts:
        return {r.date: r for r in results if r.file_id == fid}, []
    site = np.mean(site_pts, axis=0)
    res_by_date: dict[str, FileResult] = {}
    for d in dates:
        best, best_n = None, 0
        for r in results:
            if r.date != d:
                continue
            k = sum(np.linalg.norm(s.track_xy - site) < cfg.site_radius for s in r.instances)
            if k > best_n or (k == best_n and k > 0 and r.file_id == fid):
                best, best_n = r, k
        if best is not None:
            res_by_date[d] = best
    near: dict[int, float] = {}
    for r in res_by_date.values():
        for s in r.instances:
            if s.track_id > 0 and np.linalg.norm(s.track_xy - site) < cfg.site_radius:
                near[s.track_id] = near.get(s.track_id, 0.0) + s.height_m
    tids = sorted(near, key=lambda t: -near[t])
    return res_by_date, tids


def stage_files(plant_dir: Path) -> list[int]:
    return sorted(ffc._stage_plant_ids(plant_dir))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parent
    ap.add_argument("--root", type=Path, default=here)
    ap.add_argument("--output_dir", type=Path, default=here / "changes.output")
    ap.add_argument("--plant_ids", type=str, default=None,
                    help="Comma-separated Plant_LR ids for per-file figures (default: all ids on the last date)")
    args = ap.parse_args()
    cfg = StemConfig()

    stages = ffc.discover_growth_stages(args.root)
    dates = [d for _, d, _ in stages]
    print(f"[changes] {len(stages)} scan dates: {dates}")

    results: list[FileResult] = []
    for label, d, plant_dir in stages:
        print(f"[changes] {d}: loading ground")
        ground = load_ground(plant_dir, cfg)
        for pid in stage_files(plant_dir):
            try:
                xyz = ffc.load_stage_plant_xyz(plant_dir, pid)
            except (FileNotFoundError, RuntimeError, ValueError) as exc:
                print(f"    [skip] Plant_LR_{pid} @ {d}: {exc}")
                continue
            r = analyse_file(xyz, ground, d, f"Plant_LR_{pid}", cfg)
            print(f"    {d} Plant_LR_{pid}: {r.category}")
            results.append(r)

    by_date: dict[str, list[StemInstance]] = {d: [] for d in dates}
    for r in results:
        by_date[r.date].extend(r.instances)
    tracks, events = track_stems(by_date, cfg)
    n_conf = confirm_by_time_series(results, tracks, cfg)
    print(f"[changes] {n_conf} weak stem candidate(s) confirmed by the time series")

    out = args.output_dir
    img = out / "images"
    img.mkdir(parents=True, exist_ok=True)
    write_csvs(results, tracks, events, dates, out)

    axis, origin = _row_axis(results)
    files_last = sorted({r.file_id for r in results if r.date == dates[-1]}, key=_file_num)
    if args.plant_ids:
        files_last = [f"Plant_LR_{int(s)}" for s in args.plant_ids.split(",") if s.strip()]
    (img / "per_plant").mkdir(parents=True, exist_ok=True)
    for fid in files_last:
        res_by_date, tids = plant_site_files(fid, results, dates, cfg)
        colors = {tid: (STEM_COLORS[i] if i < len(STEM_COLORS) else MUTED) for i, tid in enumerate(tids)}
        plot_file_side_views(fid, res_by_date, dates, axis, origin, img / "per_plant", colors)
        plot_file_timeline(fid, res_by_date, tracks, events, dates, img / "per_plant", tids, colors)
    plot_row_map(results, tracks, dates, img)
    plot_summary(results, tracks, dates, img)
    print(f"[changes] {len(tracks)} tracked stems, {len(events)} events -> {out}")


if __name__ == "__main__":
    main()
