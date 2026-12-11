"""
====================================================================
 STEP 4 — Separate the row into INDIVIDUAL PLANTS
====================================================================

 IN   data/3_ground_removed/G-*.ply  +  results/model/et_model.joblib
 OUT  results/instances/<cloud>/plant_XX.ply   one file per plant
                                  plant_XX.png   side + top view
                                  _montage.png   every plant on a sheet
                                  _overview.png  row, one colour per plant
                                  plant_summary.csv

 WHY THIS STEP EXISTS
   Step 3 says stem or leaf for every point, but not WHICH PLANT a
   point belongs to. Looking at the whole row you cannot tell whether
   a leaf was assigned sensibly because every plant is green.
   Isolating one plant at a time is the only way to check that a leaf
   overlapping its neighbour stayed with the right stalk.

 THE METHOD — stem-seeded geodesic growing

   1. SEEDS FROM STEMS
      Every maize plant has exactly one stalk and step 3 already found
      the stem points, so clustering them (DBSCAN) gives one seed per
      plant. More reliable than seeding by height or by grid cell,
      because it uses structure the model actually detected instead of
      an assumption about plant spacing.

   2. GEODESIC ASSIGNMENT — the important part
      A leaf tip from plant A can hang physically closer to plant B's
      stalk than to its own, so straight-line assignment gives it to
      the wrong plant. That is exactly the failure this project cares
      about.

      Instead a k-nearest-neighbour graph is built over the points and
      every point goes to whichever seed is nearest ALONG THE GRAPH.
      Walking from a leaf tip back to its own stalk is a short trip
      down the leaf; reaching the neighbour's stalk means crossing
      open air, and edges longer than MAX_EDGE are cut so that path
      does not exist. Overlapping leaves therefore stay with the plant
      they are physically attached to.

   3. OCCLUSION
      Where a leaf hides part of a stalk the points are simply
      missing. The graph routes around the gap as long as the surface
      is connected somewhere, which it usually is.

   4. UNREACHABLE POINTS
      Fragments the graph cannot reach from any seed are left
      UNASSIGNED rather than forced onto the nearest plant. Forcing
      them would quietly corrupt per-plant traits like leaf area.

 RUN   python pipeline/step4_plant_instances.py
====================================================================
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfpipe as R


# ═════════════════════════════════════════════════════════════════
CONFIG = {
    "files":          ["G-DRD02-230621.ply", "G-DRD03-230629.ply"],

    # seeds
    "stem_eps":       0.05,   # m, DBSCAN radius over the stem points
    "stem_min_pts":   40,     # a stalk needs at least this many points
    "merge_xy":       0.12,   # m, seeds this close in XY are one plant

    # geodesic growing
    "graph_k":        12,     # neighbours per node
    "max_edge":       0.05,   # m, longer edges are cut so the walk cannot
                              # jump the gap between two plants

    # what counts as a plant
    "min_plant_pts":  400,
    "min_height":     0.15,   # m
    "min_leaf_frac":  0.15,   # a plant is mostly foliage

    "per_plant_png":  True,
    "max_png":        40,
}
# ═════════════════════════════════════════════════════════════════

PALETTE = ["#E6194B", "#3CB44B", "#4363D8", "#F58231", "#911EB4", "#42D4F4",
           "#F032E6", "#BFEF45", "#FABED4", "#469990", "#DCBEFF", "#9A6324",
           "#FFFAC8", "#800000", "#AAFFC3", "#808000", "#FFD8B1", "#000075",
           "#A9A9A9", "#00A5A5", "#B03060", "#5F9EA0", "#D2691E", "#556B2F"]


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))


def find_seeds(pts, labels):
    from sklearn.cluster import DBSCAN
    stem = np.where(labels == R.CLASS_STEM)[0]
    if len(stem) == 0:
        return []
    lab = DBSCAN(eps=CONFIG["stem_eps"], min_samples=10, n_jobs=-1).fit_predict(pts[stem])

    seeds = [stem[lab == c] for c in np.unique(lab)
             if c >= 0 and (lab == c).sum() >= CONFIG["stem_min_pts"]]
    if not seeds:
        return []

    # a stalk broken in two by occlusion appears as two clusters at the
    # same x,y -- merge those back into one plant
    cent = np.array([pts[s][:, :2].mean(axis=0) for s in seeds])
    used = np.zeros(len(seeds), bool)
    merged = []
    for i in range(len(seeds)):
        if used[i]:
            continue
        grp = [i]; used[i] = True
        for j in range(i + 1, len(seeds)):
            if not used[j] and np.linalg.norm(cent[i] - cent[j]) < CONFIG["merge_xy"]:
                grp.append(j); used[j] = True
        merged.append(np.concatenate([seeds[g] for g in grp]))
    merged.sort(key=lambda m: pts[m][:, 1].mean())   # order along the row
    return merged


def geodesic_assign(pts, seeds):
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    n, k = len(pts), CONFIG["graph_k"]
    d, idx = cKDTree(pts).query(pts, k=k + 1, workers=-1)
    d, idx = d[:, 1:], idx[:, 1:]

    rows = np.repeat(np.arange(n), k)
    keep = d.ravel() <= CONFIG["max_edge"]
    g = coo_matrix((d.ravel()[keep], (rows[keep], idx.ravel()[keep])),
                   shape=(n, n)).tocsr()
    g = g.maximum(g.T)

    seed_nodes = np.concatenate(seeds)
    owner = {int(nd): i for i, s in enumerate(seeds) for nd in s}
    dist, _, src = dijkstra(g, directed=False, indices=seed_nodes,
                            min_only=True, return_predecessors=True)
    assign = np.full(n, -1, int)
    ok = np.isfinite(dist)
    assign[ok] = [owner.get(int(s), -1) for s in src[ok]]
    return assign


def draw_plant(pts, labels, out_png, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cmap = {R.CLASS_STEM: "#964B28", R.CLASS_LEAF: "#3C9628"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    for a, (h, v, xl, yl, t) in zip(ax, [(1, 2, "Y [m]", "Z [m]", "side view"),
                                         (1, 0, "Y [m]", "X [m]", "top view")]):
        for c, nm in [(R.CLASS_STEM, "stem"), (R.CLASS_LEAF, "leaf")]:
            m = labels == c
            if m.any():
                a.scatter(pts[m, h], pts[m, v], s=1.4, c=cmap[c], linewidths=0,
                          label=f"{nm} ({int(m.sum()):,})")
        a.set_xlabel(xl); a.set_ylabel(yl); a.set_title(t); a.set_aspect("equal")
    ax[0].legend(markerscale=6, fontsize=8, loc="upper left")
    fig.suptitle(title, fontsize=12); fig.tight_layout()
    fig.savefig(out_png, dpi=130); plt.close(fig)


def process(fname, bundle):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t0 = time.time()
    cloud = R.GDIR / fname
    outdir = R.RESULTS / "instances" / Path(fname).stem
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"\n[{fname}]")

    pts, labels = R.predict_cloud(cloud, bundle)
    # unknown points still belong to a plant physically; treat them as leaf
    # for the purpose of growing, but keep their true label for display
    grow_labels = np.where(labels == R.CLASS_UNKNOWN, R.CLASS_LEAF, labels)
    print(f"  {len(pts):,} points   stem {(labels==R.CLASS_STEM).sum():,}   "
          f"leaf {(labels==R.CLASS_LEAF).sum():,}")

    seeds = find_seeds(pts, grow_labels)
    print(f"  stem clusters found: {len(seeds)}")
    if not seeds:
        print("  no seeds, skipping"); return

    assign = geodesic_assign(pts, seeds)
    un = int((assign < 0).sum())
    print(f"  unreachable, left unassigned: {un:,} ({100*un/len(pts):.1f}%)")

    keep, rejected = [], []
    for i in range(len(seeds)):
        m = assign == i
        n_i = int(m.sum())
        if n_i == 0:
            continue
        p, l = pts[m], labels[m]
        h = float(p[:, 2].max() - p[:, 2].min())
        lf = float((l == R.CLASS_LEAF).mean())
        if n_i < CONFIG["min_plant_pts"]:
            rejected.append(f"{n_i} pts")
        elif h < CONFIG["min_height"]:
            rejected.append(f"{h:.2f} m tall")
        elif lf < CONFIG["min_leaf_frac"]:
            rejected.append(f"{100*lf:.0f}% leaf")
        else:
            keep.append(i)
    print(f"  plants kept: {len(keep)}   rejected as fragments: {len(rejected)}")

    rows, all_p, all_c = [], [], []
    for n_out, i in enumerate(keep, 1):
        m = assign == i
        p, l = pts[m], labels[m]
        nm = f"plant_{n_out:02d}"
        R.write_ply(outdir / f"{nm}.ply", p, R.labels_to_rgb(l))
        col = hex_rgb(PALETTE[(n_out - 1) % len(PALETTE)])
        all_p.append(p); all_c.append(np.tile(col, (len(p), 1)).astype(np.uint8))
        if CONFIG["per_plant_png"] and n_out <= CONFIG["max_png"]:
            draw_plant(p, l, outdir / f"{nm}.png",
                       f"{Path(fname).stem} — {nm}   {len(p):,} pts   "
                       f"stem {(l==R.CLASS_STEM).sum():,}  leaf {(l==R.CLASS_LEAF).sum():,}")
        rows.append({"plant": nm, "points": int(m.sum()),
                     "stem": int((l == R.CLASS_STEM).sum()),
                     "leaf": int((l == R.CLASS_LEAF).sum()),
                     "height_m": round(float(p[:, 2].max() - p[:, 2].min()), 3),
                     "y_centre": round(float(p[:, 1].mean()), 3)})

    if all_p:
        R.write_ply(outdir / "_all_plants.ply", np.vstack(all_p), np.vstack(all_c))

    fig, ax = plt.subplots(figsize=(17, 4.6))
    for n_out, i in enumerate(keep, 1):
        m = assign == i
        ax.scatter(pts[m, 1], pts[m, 2], s=0.4,
                   c=PALETTE[(n_out - 1) % len(PALETTE)], linewidths=0)
    um = assign < 0
    if um.any():
        ax.scatter(pts[um, 1], pts[um, 2], s=0.4, c="#BBBBBB", linewidths=0,
                   label=f"unassigned ({int(um.sum()):,})")
        ax.legend(markerscale=12, fontsize=9, loc="upper left")
    ax.set_title(f"{Path(fname).stem} — {len(keep)} plant instances "
                 f"(stem-seeded geodesic growing)")
    ax.set_xlabel("Y [m]"); ax.set_ylabel("Z [m]"); ax.set_aspect("equal")
    fig.tight_layout(); fig.savefig(outdir / "_overview.png", dpi=140); plt.close(fig)

    ncol = 6
    nrow = int(np.ceil(len(keep) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 3.2 * nrow))
    axes = np.atleast_2d(axes)
    cmap = {R.CLASS_STEM: "#964B28", R.CLASS_LEAF: "#3C9628"}
    for a, (n_out, i) in zip(axes.ravel(), enumerate(keep, 1)):
        m = assign == i
        p, l = pts[m], labels[m]
        for c in (R.CLASS_LEAF, R.CLASS_STEM):
            mm = l == c
            if mm.any():
                a.scatter(p[mm, 1] - p[:, 1].mean(), p[mm, 2], s=0.8,
                          c=cmap[c], linewidths=0)
        a.set_title(f"plant {n_out:02d}  ({int(m.sum()):,})", fontsize=9)
        a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    for a in axes.ravel()[len(keep):]:
        a.axis("off")
    fig.suptitle(f"{Path(fname).stem} — every plant isolated", fontsize=13)
    fig.tight_layout(); fig.savefig(outdir / "_montage.png", dpi=120); plt.close(fig)

    with open(outdir / "plant_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"  -> results/instances/{Path(fname).stem}/   [{time.time()-t0:.1f}s]")


def main():
    bundle = R.load_model()
    print("=" * 66)
    print(" STEP 4 — PLANT INSTANCES  (stem-seeded, geodesic)")
    print("=" * 66)
    for f in CONFIG["files"]:
        if (R.GDIR / f).exists():
            process(f, bundle)
        else:
            print(f"  missing {f}")
    print("\nDone.")


if __name__ == "__main__":
    main()
