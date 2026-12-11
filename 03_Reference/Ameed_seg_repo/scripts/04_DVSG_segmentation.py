"""
====================================================================
 P20 Plant Segmentation
 SARG v3 — Density-Voted Stem Growing with Occlusion Handling
====================================================================

 THE PROBLEM WITH v2:
   Using "nearest stem in XY" creates straight-line (Voronoi)
   boundaries — exactly like a grid. If a leaf from Plant A
   extends into Plant B's XY region, it gets wrongly assigned
   to Plant B just because B's stem is slightly closer.

 THE FIX — DENSITY VOTING:
   Instead of "nearest stem wins", we ask:
   "Which stem's density column does this point BELONG to?"

   For every point P:
     1. Look at P's local neighbourhood (sphere of VOTE_RADIUS)
     2. Count how many neighbours are already assigned to each stem
     3. Assign P to whichever stem has the most neighbours = majority vote
     4. Iterate this multiple passes until stable (like graph cut)

   This way, a leaf that is physically connected to Plant A's stem
   will always follow A's cluster — even if it spatially overlaps
   with Plant B's region.

 OCCLUSION HANDLING:
   - Pass 1: Assign core points (close to stem, unambiguous)
   - Pass 2: Density-vote the boundary/overlap points
   - Pass 3: Fill remaining unassigned using local majority
   This three-pass approach handles overlapping leaves correctly.

====================================================================
"""

import open3d as o3d
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from scipy.spatial import cKDTree
from pathlib import Path
import time, sys
from collections import Counter

# ══════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════
PLY_FILE          = Path(r"C:\Users\ameed\Downloads\P20_PlantSegmentation\data\test_1_pc_downsampled_outlier_removal.ply")
OUTPUT_DIR        = Path(r"C:\Users\ameed\Downloads\P20_PlantSegmentation\output\sarg_v3")
CC_DIR            = OUTPUT_DIR / "cloudcompare"

EXPECTED_PLANTS   = 3

# Stem detection
STEM_DENSITY_R    = 0.05   # XY radius to measure column density
STEM_MIN_SEP      = 0.28  # min XY distance between two stems

# Pass 1 — core assignment (unambiguous points close to stem)
CORE_RADIUS       = 0.17   # points within this XY dist from stem = core (certain)

# Pass 2 — density voting for boundary/occluded points
VOTE_RADIUS       = 0.04   # 3D neighbourhood radius for voting
VOTE_PASSES       = 5      # how many voting iterations (more = smoother boundary)
MAX_GROW_RADIUS   = 0.50   # absolute max XY distance a point can be from its stem

MIN_CLUSTER_SIZE  = 20

SHOW_3D_ALL       = True
SHOW_3D_EACH      = True
# ══════════════════════════════════════════════════════════════


def load_normalize(path):
    if not path.exists():
        print(f"❌ File not found: {path}"); sys.exit(1)
    pcd_raw = o3d.io.read_point_cloud(str(path))
    pts_raw = np.asarray(pcd_raw.points)
    offset  = pts_raw.min(axis=0)
    pts     = pts_raw - offset
    print(f"  Loaded {len(pts):,} points")
    print(f"  Field: {pts[:,0].max():.3f}m × {pts[:,1].max():.3f}m × {pts[:,2].max():.3f}m")
    return pts, offset


def find_stems(pts):
    """Find stem centres using XY column density (no grid, no Z bias)."""
    print(f"  Building XY density map (radius={STEM_DENSITY_R}m) ...")
    t0      = time.time()
    xy      = pts[:, :2]
    tree_xy = cKDTree(xy)

    density = np.array([
        len(tree_xy.query_ball_point(xy[i], r=STEM_DENSITY_R))
        for i in range(len(pts))
    ])
    print(f"  Done in {time.time()-t0:.1f}s  |  "
          f"max density={density.max()}  mean={density.mean():.1f}")

    # Greedy NMS — pick densest point, suppress neighbours, repeat
    order      = np.argsort(density)[::-1]
    suppressed = np.zeros(len(pts), bool)
    stems      = []

    for idx in order:
        if suppressed[idx]: continue
        stem_xy  = xy[idx]
        col_idx  = tree_xy.query_ball_point(stem_xy, r=STEM_DENSITY_R)
        stem_z   = float(np.median(pts[col_idx, 2]))   # trunk level = median Z
        stems.append([stem_xy[0], stem_xy[1], stem_z])

        nearby   = tree_xy.query_ball_point(stem_xy, r=STEM_MIN_SEP)
        suppressed[nearby] = True

        if len(stems) == EXPECTED_PLANTS: break

    if len(stems) < EXPECTED_PLANTS:
        print(f"⚠️  Only {len(stems)} stems found. Decrease STEM_MIN_SEP.")

    stems = np.array(stems)
    stems = stems[np.argsort(stems[:, 1])]   # sort by Y

    print(f"  Stem centres found: {len(stems)}")
    for i, s in enumerate(stems):
        print(f"    Plant {i}: x={s[0]:.4f}  y={s[1]:.4f}  z_trunk={s[2]:.4f}  "
              f"density={density[np.argmin(np.linalg.norm(pts[:,:2]-s[:2], axis=1))]}")

    return stems, density


def assign_core(pts, stems):
    """
    Pass 1 — assign CORE points: those very close to a stem in XY.
    These are unambiguous — they definitely belong to that plant.
    Points equidistant from two stems within CORE_RADIUS stay unassigned.
    """
    labels   = np.full(len(pts), -1, dtype=int)
    stem_xy  = stems[:, :2]
    tree_s   = cKDTree(stem_xy)

    # Get 2 nearest stems for each point
    dists, idxs = tree_s.query(pts[:, :2], k=min(2, len(stems)))
    if len(stems) == 1:
        dists = dists.reshape(-1, 1)
        idxs  = idxs.reshape(-1, 1)

    for i in range(len(pts)):
        d0 = dists[i, 0]
        if d0 > CORE_RADIUS: continue           # too far from any stem

        if len(stems) > 1:
            d1 = dists[i, 1]
            # Only assign if this stem is clearly closer (not a boundary point)
            if d1 - d0 < 0.02: continue         # ambiguous — skip for voting
        labels[i] = idxs[i, 0]

    n_core = (labels >= 0).sum()
    print(f"  Pass 1 core assigned: {n_core:,}  ({100*n_core/len(pts):.1f}%)")
    return labels


def density_vote(pts, labels, stems):
    """
    Pass 2 — iterative density voting for unassigned & boundary points.

    For each unassigned point:
      - Look at its 3D neighbours within VOTE_RADIUS
      - Count how many neighbours are assigned to each plant
      - Assign to the plant with the MOST neighbours (majority vote)
      - Only assign if within MAX_GROW_RADIUS of that stem

    Repeat VOTE_PASSES times — each pass propagates assignments
    outward from the core, following the physical connectivity
    of the plant rather than straight-line distance.
    """
    stem_xy  = stems[:, :2]
    tree_3d  = cKDTree(pts)           # full 3D tree for voting
    tree_s   = cKDTree(stem_xy)

    n_plants = len(stems)

    for pass_num in range(VOTE_PASSES):
        changed      = 0
        unassigned   = np.where(labels == -1)[0]

        if len(unassigned) == 0: break

        for i in unassigned:
            # Get 3D neighbours
            neighbours = tree_3d.query_ball_point(pts[i], r=VOTE_RADIUS)
            assigned_n = [labels[n] for n in neighbours if labels[n] >= 0]

            if len(assigned_n) == 0: continue   # no assigned neighbours yet

            # Majority vote
            vote   = Counter(assigned_n)
            winner = vote.most_common(1)[0][0]

            # Only assign if within MAX_GROW_RADIUS of the winning stem
            dist_to_winner = np.linalg.norm(pts[i, :2] - stem_xy[winner])
            if dist_to_winner > MAX_GROW_RADIUS: continue

            labels[i] = winner
            changed   += 1

        assigned_total = (labels >= 0).sum()
        print(f"  Pass {pass_num+1}/{VOTE_PASSES}: "
              f"+{changed:,} assigned  |  total={assigned_total:,}  "
              f"({100*assigned_total/len(pts):.1f}%)")

        if changed == 0: break

    return labels


def fill_remaining(pts, labels, stems):
    """
    Pass 3 — Fill any remaining unassigned points using nearest
    assigned neighbour. This handles isolated outlier points
    that density voting couldn't reach.
    """
    unassigned = np.where(labels == -1)[0]
    if len(unassigned) == 0:
        return labels

    assigned_idx = np.where(labels >= 0)[0]
    if len(assigned_idx) == 0:
        return labels

    tree_assigned = cKDTree(pts[assigned_idx])
    stem_xy       = stems[:, :2]

    for i in unassigned:
        # Only fill if within MAX_GROW_RADIUS of any stem
        dist_to_nearest_stem = np.min(
            np.linalg.norm(pts[i, :2] - stem_xy, axis=1)
        )
        if dist_to_nearest_stem > MAX_GROW_RADIUS:
            continue

        # Find nearest already-assigned point
        _, nn_idx    = tree_assigned.query(pts[i], k=1)
        labels[i]    = labels[assigned_idx[nn_idx]]

    remaining = (labels == -1).sum()
    print(f"  Pass 3 fill: {remaining:,} still unassigned (true noise/outliers)")
    return labels


def filter_reindex(labels, min_size):
    for lbl in sorted(set(labels) - {-1}):
        if (labels == lbl).sum() < min_size:
            labels[labels == lbl] = -1
    valid     = sorted(set(labels) - {-1})
    remap     = {old: new for new, old in enumerate(valid)}
    remap[-1] = -1
    return np.array([remap[l] for l in labels])


def build_stats(pts, labels):
    rows = []
    for lbl in sorted(set(labels) - {-1}):
        mask = labels == lbl
        cp   = pts[mask]
        rows.append({
            "plant_id" : lbl,
            "points"   : int(mask.sum()),
            "x_ctr"    : round(float(cp[:,0].mean()), 4),
            "y_ctr"    : round(float(cp[:,1].mean()), 4),
            "height_m" : round(float(cp[:,2].max()-cp[:,2].min()), 4),
            "x_span_m" : round(float(cp[:,0].max()-cp[:,0].min()), 4),
            "y_span_m" : round(float(cp[:,1].max()-cp[:,1].min()), 4),
        })
    return pd.DataFrame(rows)


def make_pcd(pts, color=None, colors=None):
    p = o3d.geometry.PointCloud()
    p.points = o3d.utility.Vector3dVector(np.asarray(pts, np.float64))
    if color  is not None: p.paint_uniform_color(color)
    if colors is not None: p.colors = o3d.utility.Vector3dVector(colors)
    return p


def save_visualize(pts, labels, stems, density, df, offset):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CC_DIR.mkdir(parents=True, exist_ok=True)

    n = labels.max() + 1 if labels.max() >= 0 else 0
    cmap    = cm.get_cmap("tab20", max(n, 1))
    colors  = np.full((len(pts), 3), 0.2)
    for lbl in range(n):
        colors[labels == lbl] = cmap(lbl % 20)[:3]

    pcd_local = make_pcd(pts,          colors=colors)
    pcd_utm   = make_pcd(pts + offset, colors=colors)

    o3d.io.write_point_cloud(str(OUTPUT_DIR / "sarg_v3_all_local.ply"), pcd_local)
    o3d.io.write_point_cloud(str(CC_DIR     / "all_plants_utm.ply"),    pcd_utm)

    for lbl in range(n):
        mask = labels == lbl
        c    = list(cmap(lbl % 20)[:3])
        o3d.io.write_point_cloud(str(OUTPUT_DIR / f"plant_{lbl}_local.ply"),
                                 make_pcd(pts[mask], color=c))
        o3d.io.write_point_cloud(str(CC_DIR / f"plant_{lbl}_utm.ply"),
                                 make_pcd(pts[mask] + offset, color=c))

    o3d.io.write_point_cloud(str(CC_DIR / "stem_centres_utm.ply"),
                             make_pcd(stems + offset, color=[1, 0, 0]))
    df.to_csv(OUTPUT_DIR / "sarg_v3_stats.csv", index=False)
    df.to_csv(CC_DIR      / "plant_stats.csv",   index=False)

    # ── Plots ─────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    fig.suptitle(f"SARG v3 — Density-Voted Stem Growing | {n} plants",
                 fontsize=13, fontweight="bold")

    # Density map
    sc = axes[0].scatter(pts[:,0], pts[:,1],
                         c=density, cmap="hot", s=1.5, alpha=0.7)
    plt.colorbar(sc, ax=axes[0], label="XY column density")
    axes[0].scatter(stems[:,0], stems[:,1],
                    c="cyan", s=250, marker="*", zorder=6, label="Stem bases")
    axes[0].set_title("XY Column Density\nbright = dense trunk region")
    axes[0].set_aspect("equal")
    axes[0].legend(fontsize=8)
    axes[0].set_xlabel("X [m]"); axes[0].set_ylabel("Y [m]")

    # Segmentation top-down
    for lbl in range(n):
        mask = labels == lbl
        axes[1].scatter(pts[mask,0], pts[mask,1],
                        c=[cmap(lbl%20)[:3]], s=2, alpha=0.8,
                        label=f"Plant {lbl} ({mask.sum()} pts)")
    if (labels==-1).any():
        axes[1].scatter(pts[labels==-1,0], pts[labels==-1,1],
                        c="#333", s=0.5, alpha=0.3, label="noise")
    axes[1].scatter(stems[:,0], stems[:,1],
                    c="red", s=150, marker="*", zorder=6, label="Stems")
    axes[1].set_title("Top-Down Segmentation\n(density voting — no straight cuts)")
    axes[1].set_aspect("equal")
    axes[1].legend(fontsize=7, markerscale=2)
    axes[1].set_xlabel("X [m]"); axes[1].set_ylabel("Y [m]")

    # Side view YZ
    for lbl in range(n):
        mask = labels == lbl
        axes[2].scatter(pts[mask,1], pts[mask,2],
                        c=[cmap(lbl%20)[:3]], s=1.5, alpha=0.7,
                        label=f"Plant {lbl}")
    axes[2].scatter(stems[:,1], stems[:,2],
                    c="red", s=100, marker="*", zorder=5, label="Stem level")
    axes[2].set_title("Side View (Y vs Z)\nplant height structure")
    axes[2].legend(fontsize=8, markerscale=2)
    axes[2].set_xlabel("Y [m]"); axes[2].set_ylabel("Z [m]")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "sarg_v3_overview.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"\n  Plot saved → {OUTPUT_DIR / 'sarg_v3_overview.png'}")

    # Side view XZ
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    for lbl in range(n):
        mask = labels == lbl
        ax2.scatter(pts[mask,0], pts[mask,2],
                    c=[cmap(lbl%20)[:3]], s=1.5, alpha=0.7, label=f"Plant {lbl}")
    ax2.scatter(stems[:,0], stems[:,2], c="red", s=100, marker="*", zorder=5)
    ax2.set_xlabel("X [m]"); ax2.set_ylabel("Z [m]")
    ax2.set_title("Front View (X vs Z)")
    ax2.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "sarg_v3_front_view.png", dpi=150, bbox_inches="tight")
    plt.show()

    # Stats table
    print("\n  ── Final plant statistics ─────────────────────────")
    print(df.to_string(index=False))
    print("  ──────────────────────────────────────────────────")

    # Saved files
    print("\n  Saved files:")
    for f in sorted(OUTPUT_DIR.rglob("*")):
        if f.is_file():
            print(f"    {f.relative_to(OUTPUT_DIR)}")

    # 3D all plants
    if SHOW_3D_ALL:
        geoms = [pcd_local]
        for s in stems:
            sp = o3d.geometry.TriangleMesh.create_sphere(radius=0.018)
            sp.translate(s); sp.paint_uniform_color([1, 0, 0])
            geoms.append(sp)
        print("\n  3D viewer — all plants (red = stem base). Close to continue ...")
        o3d.visualization.draw_geometries(
            geoms,
            window_name=f"SARG v3 — {n} plants  |  red = stem base",
            width=1280, height=720)

    # 3D each plant
    if SHOW_3D_EACH:
        for lbl in range(n):
            mask = labels == lbl
            row  = df[df.plant_id == lbl].iloc[0]
            c    = list(cmap(lbl % 20)[:3])
            sp   = o3d.geometry.TriangleMesh.create_sphere(radius=0.015)
            sp.translate(stems[lbl]); sp.paint_uniform_color([1, 0, 0])
            print(f"\n  Plant {lbl}: {mask.sum()} pts | "
                  f"height={row.height_m:.3f}m | "
                  f"span={row.x_span_m:.3f}×{row.y_span_m:.3f}m")
            o3d.visualization.draw_geometries(
                [make_pcd(pts[mask], color=c), sp],
                window_name=f"SARG v3 — Plant {lbl}  |  {mask.sum()} pts",
                width=960, height=720)


def main():
    print("\n" + "="*62)
    print("  SARG v3 — Density-Voted Stem Growing")
    print("  Occlusion-aware plant segmentation")
    print("="*62)

    t0 = time.time()

    # 1. Load
    print("\n[1/5] Loading ...")
    pts, offset = load_normalize(PLY_FILE)

    # 2. Find stems via XY column density
    print("\n[2/5] Finding stem centres ...")
    stems, density = find_stems(pts)

    # 3. Pass 1: core assignment
    print("\n[3/5] Pass 1 — Core assignment (unambiguous stem points) ...")
    labels = assign_core(pts, stems)

    # 4. Pass 2: density voting for boundary/occluded points
    print(f"\n[4/5] Pass 2 — Density voting ({VOTE_PASSES} iterations) ...")
    labels = density_vote(pts, labels, stems)

    # 5. Pass 3: fill remaining
    print("\n[4/5] Pass 3 — Filling remaining unassigned ...")
    labels = fill_remaining(pts, labels, stems)

    labels = filter_reindex(labels, MIN_CLUSTER_SIZE)

    n = labels.max() + 1 if labels.max() >= 0 else 0
    print(f"\n  ✅ Final: {n} plant clusters")
    print(f"  Noise  : {(labels==-1).sum():,} pts ({100*(labels==-1).sum()/len(pts):.1f}%)")

    # 6. Stats + save + visualise
    print("\n[5/5] Saving and visualising ...")
    df = build_stats(pts, labels)
    save_visualize(pts, labels, stems, density, df, offset)

    print(f"\n{'='*62}")
    print(f"  ✅ SARG v3 complete in {time.time()-t0:.1f}s")
    print(f"  Results → {OUTPUT_DIR}")
    print(f"{'='*62}")
    print()
    print("  TUNING GUIDE:")
    print("  ┌─────────────────────────────────────────────────────────┐")
    print("  │ Stems in wrong XY spot  → decrease STEM_DENSITY_R      │")
    print("  │ Two plants share a stem → decrease STEM_MIN_SEP         │")
    print("  │ Leaves still cut off    → increase MAX_GROW_RADIUS      │")
    print("  │ Boundary still jagged   → increase VOTE_PASSES          │")
    print("  │ Boundary too smooth     → decrease VOTE_RADIUS          │")
    print("  │ Occluded leaf misassign → decrease CORE_RADIUS slightly  │")
    print("  └─────────────────────────────────────────────────────────┘")


if __name__ == "__main__":
    main()