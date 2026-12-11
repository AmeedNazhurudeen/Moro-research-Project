"""
====================================================================
 STEP 5 — Split every plant into INDIVIDUAL LEAVES
====================================================================

 IN   results/instances/<cloud>/plant_XX.ply     (step 4 output; brown = stem,
                                                  anything else = leaf)
 OUT  results/leaves/<method>/<cloud>/
          plant_XX_leaves.ply   one colour per leaf (stem brown, unassigned grey)
          plant_XX_leaves.png   side + top view
          _montage.png          every plant on one sheet
          leaf_summary.csv      leaf id, points, midrib length, insertion height

 PLAN A  (method "A")  stem-anchored geodesic leaf growing
   1. fit the stem centreline (densest stem column per height slice)
   2. attachment points = leaf points within `att_radius` of the stem
   3. cluster them by height (peaks of a smoothed histogram, one peak per
      node) and by azimuth (alternating left/right leaves) -> one seed
      group per leaf base; bases closer than `base_merge` are one leaf
   4. kNN graph over the leaf points, edges longer than `max_edge` cut
   5. multi-source Dijkstra: every leaf point goes to the nearest seed
      ALONG THE GRAPH
   6. fragments < `min_leaf_pts` are merged into the neighbouring leaf with
      the most shared edges; unreachable points stay unassigned
   7. optional (`midrib`): trace each leaf's midrib and re-assign points by
      distance to the midrib, which repairs crossing leaves

 PLAN B  (method "B")  baseline: delete the stem, connected components of the
   leaf graph.  Fast, fails wherever two leaves touch.

 RUN   python pipeline/step5_leaf_instances.py [--method A|B]
====================================================================
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfpipe as R
import leaf_tracer as LT

# ═════════════════════════════════════════════════════════════════
CONFIG = {
    "files":          ["G-DRD02-230621.ply", "G-DRD03-230629.ply"],
    "method":         "D",     # D = best (see README 10b); A, B, C kept for comparison

    # graph
    "graph_k":        12,
    "max_edge":       0.04,    # m, cut longer kNN edges

    # leaf bases (Plan A)
    "stem_bin":       0.04,    # m, height slice for the centreline
    "att_radius":     0.05,    # m, leaf points this close to the stem are attachment points
    "att_mode":       "both",  # stem | centreline | both
    "extrap":         1.0,     # 1 = continue the stalk's lean above its top
    "peak_rel":       0.05,    # a base peak must reach this fraction of the tallest
    "az_split":       "peaks",  # kmeans2 | peaks | none
    "az_dist":        50,      # deg, min azimuth separation of two leaves in one band
    "az_rel":         0.3,     # azimuth peak height relative to the tallest
    "z_bin":          0.06,    # m, minimum height separation of two leaf bases
    "min_attach":     25,      # attachment points a base needs
    "split_R":        0.55,    # azimuth resultant below this => try left/right split
    "base_merge":     0.04,    # m, bases closer than this (3D) are one leaf

    # clean-up
    "tip_model":      str(R.RESULTS / "model" / "leaf_tip_verifier.joblib"),   # Plan E
    "tip_thr":        0.5,     # Plan E: keep a candidate peak when the verifier says >= this probability
    "tip_cand_persist": 0.03,  # Plan E: candidate peaks start at this persistence
    "min_leaf_pts":   300,   # (A/B/C used 150)
    "orphan_as_leaf": True,    # unreachable components >= min_leaf_pts become leaves
    # Plan C (orientation-aware growth)
    "frame_k":        24,
    "crease_deg":     40,      # cut kNN edges whose normals differ more than this
    "a_n":            6.0,     # extra cost for normal change
    "a_t":            3.0,     # extra cost for tangent (leaf direction) change
    # Plan D (tip-persistence midrib tracing + random walker), see leaf_tracer.py
    "sig_d":          0.012,   # m, distance scale of the walker's conductance
    "sig_a":          25.0,    # deg, normal-change scale
    "sig_p":          0.006,   # m, layer-separation (displacement along the normal) scale
    "tip_persist":    0.13,    # m, a peak of the geodesic distance must stand this far above its saddle
    "tip_min_len":    0.10,    # m, minimum leaf length from the stalk
    "midrib":         False,
    "midrib_margin":  1.3,     # reassign only if another midrib is this much closer
    "midrib_step":    0.025,   # m, geodesic bin for midrib centroids

    # stalk / sheath clean-up (Plan D)
    "stem_refine":    True,
    "stem_r":         0.035,   # m from the stalk axis
    "stem_any_r":     0.025,   # m: everything this close to the axis below the stalk top is stalk/sheath
    "vert_min":       0.80,    # |principal axis . z| : surface runs vertically
    "elong_min":      1.5,     # principal / second axis ratio

    "min_leaf_height": 0.08,   # m above the plant base; lower "leaves" are weeds / debris (Plan D)
    "stalk_surface_r": 0.015,  # m, where a blade is taken to start (length measurement; +-1 cm here = +-1-4 cm leaf length)
    "min_plant_pts":  1500,    # plants smaller than this are not segmented
    "png":            True,
}
# ═════════════════════════════════════════════════════════════════

PALETTE = ["#E6194B", "#3CB44B", "#4363D8", "#F58231", "#911EB4", "#42D4F4",
           "#F032E6", "#BFEF45", "#FABED4", "#469990", "#DCBEFF", "#9A6324",
           "#800000", "#AAFFC3", "#808000", "#000075", "#00A5A5", "#B03060"]
STEM_COL = "#5a3a22"
UNASSIGNED_COL = "#BBBBBB"


# ─────────────────────────────────────────────────────────────────
def load_plant(path):
    """xyz + boolean stem mask. Step 4 coloured stem brown (150,75,40);
    leaf green; unknown black (treated as leaf)."""
    from plyfile import PlyData
    v = PlyData.read(str(path))["vertex"].data
    pts = np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float64)
    stem = (np.asarray(v["red"]) > 120) & (np.asarray(v["green"]) < 110)
    return pts, stem


def local_frames(P, k=24):
    """PCA frame per point: unit normal (smallest axis) and unit tangent
    (largest axis = direction the leaf runs). Leaves are thin sheets, so two
    leaves that touch or cross have DIFFERENT normals/tangents at the contact."""
    from scipy.spatial import cKDTree
    _, idx = cKDTree(P).query(P, k=min(k, len(P)), workers=-1)
    Q = P[idx] - P[idx].mean(axis=1, keepdims=True)
    C = np.einsum("nki,nkj->nij", Q, Q) / Q.shape[1]
    w, v = np.linalg.eigh(C)                 # ascending
    return v[:, :, 0], v[:, :, 2], w[:, 0] / np.maximum(w.sum(axis=1), 1e-12)


def build_graph(P, k, max_edge, frames=None, crease_deg=None, a_n=0.0, a_t=0.0):
    """kNN graph. With `frames` (Plan C) edge cost = d * (1 + a_n*(1-|n.n'|) +
    a_t*(1-|t.t'|)) and edges across a sharp crease (normal angle > crease_deg)
    are removed, so growth prefers to stay inside ONE smooth sheet."""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    n = len(P)
    k = min(k, n - 1)
    d, idx = cKDTree(P).query(P, k=k + 1, workers=-1)
    d, idx = d[:, 1:], idx[:, 1:]
    rows = np.repeat(np.arange(n), k)
    cols = idx.ravel()
    w = d.ravel().copy()
    keep = w <= max_edge
    if frames is not None:
        N, T, _ = frames
        cn = np.abs((N[rows] * N[cols]).sum(axis=1))
        ct = np.abs((T[rows] * T[cols]).sum(axis=1))
        w = w * (1 + a_n * (1 - cn) + a_t * (1 - ct))
        if crease_deg:
            keep &= cn >= np.cos(np.deg2rad(crease_deg))
    g = coo_matrix((w[keep], (rows[keep], cols[keep])), shape=(n, n)).tocsr()
    return g.maximum(g.T)


# ─────────────────────────────────────────────────────────────────
#  stem centreline
# ─────────────────────────────────────────────────────────────────
def fit_centreline(pts, stem, bin_h, extrap=0.0):
    """Returns f(z)->(n,2) xy of the stalk. Per height slice take the densest
    3 cm cell of stem points (so a second, thinner column does not drag the
    line off the main stalk), then interpolate and clamp."""
    S = pts[stem]
    if len(S) < 30:
        low = pts[pts[:, 2] <= np.percentile(pts[:, 2], 10)]
        c = np.median(low[:, :2], axis=0)
        return (lambda z: np.tile(c, (len(np.atleast_1d(z)), 1))), False
    zb = np.floor((S[:, 2] - S[:, 2].min()) / bin_h).astype(int)
    zs, xy = [], []
    for b in np.unique(zb):
        m = zb == b
        if m.sum() < 5:
            continue
        q = S[m]
        cell = np.floor(q[:, :2] / 0.03).astype(np.int64)
        key = cell[:, 0] * 1_000_003 + cell[:, 1]
        # densest cell, counting its 8 neighbours too
        u, inv = np.unique(key, return_inverse=True)
        cnt = np.bincount(inv)
        best = cell[inv == cnt.argmax()][0]
        near = (np.abs(cell - best) <= 1).all(axis=1)
        zs.append(q[:, 2].mean()); xy.append(q[near, :2].mean(axis=0))
    if len(zs) < 2:
        c = np.median(S[:, :2], axis=0)
        return (lambda z: np.tile(c, (len(np.atleast_1d(z)), 1))), True
    zs = np.array(zs); xy = np.array(xy)
    o = np.argsort(zs); zs, xy = zs[o], xy[o]
    if len(zs) >= 5:      # light smoothing
        k = np.ones(3) / 3
        xy = np.column_stack([np.convolve(np.pad(xy[:, i], 1, mode="edge"), k, "valid")
                              for i in range(2)])

    # lean of the top 12 cm of stalk, continued upward through the whorl
    top = zs >= zs[-1] - 0.12
    slope = np.zeros(2)
    if extrap > 0 and top.sum() >= 3:
        slope = np.array([np.polyfit(zs[top], xy[top, i], 1)[0] for i in range(2)])
        slope = np.clip(slope, -0.5, 0.5) * extrap
    z_top, xy_top = zs[-1], xy[-1]

    def f(z):
        z = np.atleast_1d(z)
        out = np.column_stack([np.interp(z, zs, xy[:, 0]), np.interp(z, zs, xy[:, 1])])
        up = z > z_top
        out[up] = xy_top + np.outer(z[up] - z_top, slope)
        return out
    return f, True


# ─────────────────────────────────────────────────────────────────
#  leaf bases
# ─────────────────────────────────────────────────────────────────
def find_bases(L, S, cl, has_stem, cfg):
    """Seed groups (arrays of indices into L). One per leaf base."""
    from scipy.spatial import cKDTree
    from scipy.signal import find_peaks
    from scipy.ndimage import gaussian_filter1d

    c_xy = cl(L[:, 2])
    d_cl = np.linalg.norm(L[:, :2] - c_xy, axis=1)
    mode = cfg["att_mode"]
    if len(S) >= 30 and mode in ("stem", "both"):
        d_st, _ = cKDTree(S).query(L, k=1, workers=-1)
        near = d_st <= cfg["att_radius"]
        if mode == "both":
            near |= d_cl <= cfg["att_radius"]
    else:
        near = d_cl <= cfg["att_radius"]
    att = np.where(near)[0]
    if len(att) < cfg["min_attach"]:
        return [], c_xy

    za = L[att, 2]
    res = cfg["z_bin"] / 3.0
    edges = np.arange(za.min() - res, za.max() + 2 * res, res)
    h, _ = np.histogram(za, bins=edges)
    hs = gaussian_filter1d(h.astype(float), 1.0)
    pk, _ = find_peaks(hs, distance=max(1, int(round(cfg["z_bin"] / res))),
                       height=max(cfg["min_attach"] / 4.0, cfg["peak_rel"] * hs.max()))
    if len(pk) == 0:
        return [], c_xy
    zc = 0.5 * (edges[pk] + edges[pk + 1])
    band = np.abs(za[:, None] - zc[None, :]).argmin(axis=1)
    ok = np.abs(za - zc[band]) <= cfg["z_bin"]

    groups = []   # (indices into L, mean azimuth vector)
    for b in range(len(zc)):
        m = att[(band == b) & ok]
        if len(m) < cfg["min_attach"]:
            continue
        v = L[m, :2] - c_xy[m]
        r = np.linalg.norm(v, axis=1)
        u = v / np.maximum(r, 1e-9)[:, None]
        w = r > 0.015
        parts = [m]
        if cfg["az_split"] == "peaks" and w.sum() >= 2 * cfg["min_attach"]:
            th = np.arctan2(u[:, 1], u[:, 0])
            nb = 36
            hh, _ = np.histogram(th[w], bins=nb, range=(-np.pi, np.pi))
            hs_ = gaussian_filter1d(hh.astype(float), 1.5, mode="wrap")
            tri = np.tile(hs_, 3)
            pk_, _ = find_peaks(tri, distance=max(1, int(cfg["az_dist"] / 10)),
                                height=cfg["az_rel"] * max(hs_.max(), 1e-9))
            pk_ = np.unique(pk_[(pk_ >= nb) & (pk_ < 2 * nb)] - nb)
            if len(pk_) >= 2:
                cen_th = -np.pi + (pk_ + 0.5) * (2 * np.pi / nb)
                dd = np.abs(np.angle(np.exp(1j * (th[:, None] - cen_th[None, :]))))
                own = dd.argmin(axis=1)
                p = [m[own == q] for q in range(len(pk_))]
                p = [x for x in p if len(x) >= cfg["min_attach"]]
                if len(p) >= 2:
                    parts = p
        elif cfg["az_split"] == "kmeans2" and w.sum() >= 2 * cfg["min_attach"]:
            R_ = np.linalg.norm(u[w].mean(axis=0))
            if R_ < cfg["split_R"]:
                from sklearn.cluster import KMeans
                km = KMeans(2, n_init=5, random_state=0).fit(u[w])
                lab = np.full(len(m), -1)
                lab[w] = km.labels_
                if (~w).any():
                    lab[~w] = km.predict(u[~w])
                p = [m[lab == 0], m[lab == 1]]
                if min(len(p[0]), len(p[1])) >= cfg["min_attach"]:
                    parts = p
        for p in parts:
            vv = L[p, :2] - c_xy[p]
            a = vv.mean(axis=0)
            a = a / max(np.linalg.norm(a), 1e-9)
            groups.append((p, a))

    # bases that nearly coincide are one leaf
    merged = []
    for g_idx, a in groups:
        cen = L[g_idx].mean(axis=0)
        for mg in merged:
            if (np.linalg.norm(cen - mg["cen"]) < cfg["base_merge"]
                    and float(a @ mg["a"]) > 0.5):
                mg["idx"] = np.concatenate([mg["idx"], g_idx])
                mg["cen"] = L[mg["idx"]].mean(axis=0)
                break
        else:
            merged.append({"idx": g_idx, "cen": cen, "a": a})
    return [m["idx"] for m in merged], c_xy


# ─────────────────────────────────────────────────────────────────
#  growing and clean-up
# ─────────────────────────────────────────────────────────────────
def geodesic_grow(g, seeds):
    from scipy.sparse.csgraph import dijkstra
    n = g.shape[0]
    owner = {}
    for i, s in enumerate(seeds):
        for nd in s:
            owner.setdefault(int(nd), i)
    seed_nodes = np.array(list(owner.keys()))
    dist, _, src = dijkstra(g, directed=False, indices=seed_nodes,
                            min_only=True, return_predecessors=True)
    lab = np.full(n, -1, int)
    ok = np.isfinite(dist)
    lab[ok] = [owner.get(int(s), -1) for s in src[ok]]
    return lab, dist


def merge_fragments(g, lab, min_pts):
    """Fold leaves with < min_pts points into the neighbour sharing most edges."""
    lab = lab.copy()
    coo = g.tocoo()
    a, b = coo.row, coo.col
    for _ in range(50):
        ids, cnt = np.unique(lab[lab >= 0], return_counts=True)
        small = [(c, i) for i, c in zip(ids, cnt) if c < min_pts]
        if not small:
            break
        small.sort()
        changed = False
        for c, i in small:
            m = (lab[a] == i) & (lab[b] >= 0) & (lab[b] != i)
            if m.any():
                nb, nc = np.unique(lab[b][m], return_counts=True)
                lab[lab == i] = nb[nc.argmax()]
            else:
                lab[lab == i] = -1
            changed = True
        if not changed:
            break
    return lab


def component_orphans(g, lab, min_pts):
    """Connected components holding no seed; large ones become their own leaves."""
    from scipy.sparse.csgraph import connected_components
    lab = lab.copy()
    _, cc = connected_components(g, directed=False)
    nxt = lab.max() + 1
    for c in np.unique(cc[lab < 0]):
        m = (cc == c) & (lab < 0)
        if m.sum() >= min_pts:
            lab[m] = nxt; nxt += 1
    return lab


def midrib_of(L, nodes, base_nodes, g, step):
    """Midrib polyline of one leaf: centroids of the leaf's points binned by
    geodesic distance from its base. Returns (polyline, geodesic_dist_per_node)."""
    from scipy.sparse.csgraph import dijkstra
    sub = g[nodes][:, nodes]
    loc = {int(n): i for i, n in enumerate(nodes)}
    src = np.array([loc[int(b)] for b in base_nodes if int(b) in loc])
    if len(src) == 0:
        src = np.array([0])
    d = dijkstra(sub, directed=False, indices=src, min_only=True)
    ok = np.isfinite(d)
    if ok.sum() < 5:
        return np.zeros((0, 3)), d
    bins = np.floor(d[ok] / step).astype(int)
    P = L[nodes][ok]
    poly = np.array([P[bins == b].mean(axis=0) for b in np.unique(bins)
                     if (bins == b).sum() >= 3])
    if len(poly) >= 5:   # smooth
        k = np.ones(3) / 3
        poly = np.column_stack([np.concatenate([[poly[0, i]],
                                np.convolve(poly[:, i], k, "valid"), [poly[-1, i]]])
                                for i in range(3)])
    return poly, d


PM_PARAMS = {}


def path_midrib(L, nodes, base_nodes, g, step=0.01, centre_r=0.015, win=0.03):
    centre_r = PM_PARAMS.get('centre_r', centre_r); win = PM_PARAMS.get('win', win)
    """Robust midrib of one leaf: farthest point (tip) from the base along the leaf graph,
    shortest path back, resampled every 1 cm, re-centred on the blade (mean of the leaf's
    points within `centre_r`), smoothed over `win`. Returns (polyline, length)."""
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree
    sub = g[nodes][:, nodes]
    loc = {int(n): i for i, n in enumerate(nodes)}
    src = np.array([loc[int(b)] for b in base_nodes if int(b) in loc])
    if len(src) == 0:
        src = np.array([0])
    d, pred, _ = dijkstra(sub, directed=False, indices=src, min_only=True, return_predecessors=True)
    fin = np.where(np.isfinite(d))[0]
    if len(fin) < 5:
        return np.zeros((0, 3)), 0.0
    tip = fin[np.argmax(d[fin])]
    path, v = [], int(tip)
    while v >= 0:
        path.append(v); v = int(pred[v])
    P = L[nodes][path][::-1]
    if len(P) < 3:
        return P, 0.0
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    t = np.concatenate([[0], np.cumsum(seg)])
    tt = np.arange(0, t[-1], step)
    if len(tt) < 3:
        return P, float(t[-1])
    R_ = np.column_stack([np.interp(tt, t, P[:, i]) for i in range(3)])
    tree = cKDTree(L[nodes])
    C = np.array([L[nodes][tree.query_ball_point(q, centre_r)].mean(axis=0) for q in R_]) if centre_r > 0 else R_
    k = max(int(win / step), 1) | 1
    ker = np.ones(k) / k
    pad = k // 2
    Sm = np.column_stack([np.convolve(np.pad(C[:, i], pad, mode="edge"), ker, "valid") for i in range(3)])
    # centring/smoothing pull both ends inward; pin the ends to the real base and tip
    Sm = np.vstack([R_[:1], Sm[1:-1], R_[-1:]])
    length = float(np.linalg.norm(np.diff(Sm, axis=0), axis=1).sum())
    return Sm, length


def midrib_reassign(L, lab, seeds_by_leaf, g, cfg):
    from scipy.spatial import cKDTree
    polys, owners = [], []
    for l in np.unique(lab[lab >= 0]):
        nodes = np.where(lab == l)[0]
        poly, _ = midrib_of(L, nodes, seeds_by_leaf.get(int(l), nodes[:1]), g, cfg["midrib_step"])
        if len(poly) < 2:
            continue
        seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
        t = np.concatenate([[0], np.cumsum(seg)])
        tt = np.arange(0, t[-1], 0.01)
        dense = np.column_stack([np.interp(tt, t, poly[:, i]) for i in range(3)])
        polys.append(dense); owners.append(np.full(len(dense), l))
    if len(polys) < 2:
        return lab
    M = np.vstack(polys); ow = np.concatenate(owners)
    tree = cKDTree(M)
    d_all, i_all = tree.query(L, k=min(40, len(M)), workers=-1)
    new = lab.copy()
    for p in np.where(lab >= 0)[0]:
        own = ow[i_all[p]]
        d = d_all[p]
        same = own == lab[p]
        if not same.any():
            continue
        d_own = d[same].min()
        o = ~same
        if o.any():
            j = d[o].argmin()
            if d[o][j] * cfg["midrib_margin"] < d_own:
                new[p] = own[o][j]
    return new


# ─────────────────────────────────────────────────────────────────
#  one plant
# ─────────────────────────────────────────────────────────────────
_VERIFIER = {}


def _tip_verifier(cfg):
    """Plan E: the learned tip verifier (trained on the hand-segmented leaves), loaded once."""
    key = str(cfg.get("tip_model"))
    if key not in _VERIFIER:
        import joblib
        import leaf_learn as LL
        m = joblib.load(cfg["tip_model"])
        _VERIFIER[key] = LL.make_selector(m, cfg.get("tip_thr", 0.5))
    return _VERIFIER[key]


def segment_plant(pts, stem, cfg):
    """Returns dict: lab (per ALL points, -1 stem/unassigned), info.
    Plan D first moves sheath/stalk chunks the classifier called leaf back to stem
    (res["stem2"] is the refined mask).
    Plan E = Plan D + a learned verifier that decides which distance peaks are real leaf tips."""
    if cfg["method"] == "E":
        cfg = dict(cfg, method="D", tip_selector=_tip_verifier(cfg))
    if cfg.get("stem_refine") and cfg["method"] == "D" and stem.sum() >= 30:
        cl0, _ = fit_centreline(pts, stem, cfg["stem_bin"], cfg["extrap"])
        stem = LT.refine_stem(pts, stem, cl0, cfg)
    res = _segment_plant(pts, stem, cfg)
    res["stem2"] = stem
    return res


def _segment_plant(pts, stem, cfg):
    li = np.where(~stem)[0]
    L, S = pts[li], pts[stem]
    out = np.full(len(pts), -1, int)
    if len(L) < cfg["min_plant_pts"] // 2:
        return {"lab": out, "L_idx": li, "bases": [], "cl": None, "g": None, "L": L, "ll": np.full(len(L), -1)}

    cl, has_stem = fit_centreline(pts, stem, cfg["stem_bin"], cfg["extrap"])
    g = build_graph(L, cfg["graph_k"], cfg["max_edge"])
    g0 = g
    if cfg["method"] == "C":
        fr = local_frames(L, cfg["frame_k"])
        g = build_graph(L, cfg["graph_k"], cfg["max_edge"], fr,
                        cfg["crease_deg"], cfg["a_n"], cfg["a_t"])

    if cfg["method"] == "D":
        o = LT.segment_D(L, S, cl, cfg)
        ll = o["ll"]
        g = g0 = o["g_plain"]
        if cfg["orphan_as_leaf"]:
            ll = component_orphans(g0, ll, cfg["min_leaf_pts"])
        ll = merge_fragments(g0, ll, cfg["min_leaf_pts"])
        # ground-level clutter (weeds, debris): a "leaf" that never rises above the plant base
        zbase = float(pts[:, 2].min())
        for l in np.unique(ll[ll >= 0]):
            if L[ll == l, 2].max() - zbase < cfg["min_leaf_height"]:
                ll[ll == l] = -1
        D = o["D"]
        seeds_by_leaf = {}
        for l in np.unique(ll[ll >= 0]):
            nd = np.where(ll == l)[0]
            dd = D[nd]
            seeds_by_leaf[int(l)] = nd[np.argsort(dd)[:10]]
    elif cfg["method"] == "B":
        from scipy.sparse.csgraph import connected_components
        _, cc = connected_components(g, directed=False)
        ids, cnt = np.unique(cc, return_counts=True)
        ll = np.full(len(L), -1)
        c_xy = cl(L[:, 2])
        d_cl = np.linalg.norm(L[:, :2] - c_xy, axis=1)
        seeds_by_leaf = {}
        k = 0
        for c, n in zip(ids, cnt):
            if n >= cfg["min_leaf_pts"]:
                m = np.where(cc == c)[0]
                ll[m] = k
                seeds_by_leaf[k] = m[[d_cl[m].argmin()]]
                k += 1
        bases = [seeds_by_leaf[i] for i in range(k)]
    else:
        bases, _ = find_bases(L, S, cl, has_stem, cfg)
        if not bases:
            return {"lab": out, "L_idx": li, "bases": [], "cl": cl, "g": g, "L": L,
                    "ll": np.full(len(L), -1), "seeds": {}}
        ll, _ = geodesic_grow(g, bases)
        if cfg["orphan_as_leaf"]:
            ll = component_orphans(g, ll, cfg["min_leaf_pts"])
        ll = merge_fragments(g0, ll, cfg["min_leaf_pts"])
        seeds_by_leaf = {i: np.array(b) for i, b in enumerate(bases)}
        if cfg["midrib"]:
            ll = midrib_reassign(L, ll, seeds_by_leaf, g, cfg)
            ll = merge_fragments(g, ll, cfg["min_leaf_pts"])

    # relabel 0..n-1 ordered by insertion height (lowest = leaf 1)
    ids = [i for i in np.unique(ll) if i >= 0]
    ins = {}
    for i in ids:
        sd = seeds_by_leaf.get(int(i))
        if sd is None or len(sd) == 0 or not np.isin(sd, np.where(ll == i)[0]).any():
            nodes = np.where(ll == i)[0]
            c_xy = cl(L[nodes, 2])
            sd = nodes[[np.linalg.norm(L[nodes, :2] - c_xy, axis=1).argmin()]]
        else:
            sd = sd[ll[sd] == i]
        seeds_by_leaf[int(i)] = sd
        ins[i] = float(L[sd, 2].mean())
    order = sorted(ids, key=lambda i: ins[i])
    remap = {old: new for new, old in enumerate(order)}
    ll2 = np.array([remap.get(int(v), -1) for v in ll])
    seeds2 = {remap[o]: seeds_by_leaf[o] for o in order}
    out[li] = ll2
    return {"lab": out, "L_idx": li, "L": L, "ll": ll2, "g": g0, "cl": cl,
            "bases": [seeds2[i] for i in range(len(order))], "seeds": seeds2}


def leaf_table(pts, stem, res, cfg, base_z):
    """Per-leaf measurements for one segmented plant."""
    L, ll, g = res["L"], res["ll"], res["g"]
    rows = []
    for l in range(int(ll.max()) + 1 if len(ll) and ll.max() >= 0 else 0):
        nodes = np.where(ll == l)[0]
        if len(nodes) == 0:
            continue
        poly, length = path_midrib(L, nodes, res["seeds"][l], g)
        if len(poly) > 1 and res.get("cl") is not None:
            # the midrib starts where the leaf POINTS start (up to att_radius from the axis);
            # a blade really starts at the collar on the stalk surface (~2 cm from the axis)
            c0 = np.asarray(res["cl"](np.array([poly[0, 2]]))[0])
            gap = float(np.linalg.norm(poly[0, :2] - c0)) - cfg["stalk_surface_r"]
            if gap > 0:
                u = poly[min(6, len(poly) - 1)] - poly[0]            # initial direction of the blade
                hfrac = float(np.linalg.norm(u[:2]) / max(np.linalg.norm(u), 1e-9))
                # steep leaves climb along the stalk: the radial gap is a longer 3-D distance
                length += float(min(gap / max(hfrac, 0.25), 0.12))
        straight = float(np.linalg.norm(poly[-1] - poly[0])) if len(poly) > 1 else 0.0
        P = L[nodes]
        ev = np.sort(np.linalg.eigvalsh(np.cov((P - P.mean(0)).T)))[::-1]
        sd = res["seeds"][l]
        rows.append({
            "leaf": l + 1, "points": int(len(nodes)),
            "midrib_length_m": round(length, 3),
            "tortuosity": round(length / straight, 2) if straight > 0 else 0.0,
            "elongation": round(float(np.sqrt(ev[0] / max(ev[1], 1e-12))), 2),
            "insertion_height_m": round(float(L[sd, 2].mean() - base_z), 3),
            "tip_height_m": round(float(P[:, 2].max() - base_z), 3),
        })
    return rows


# ─────────────────────────────────────────────────────────────────
#  figures
# ─────────────────────────────────────────────────────────────────
def draw(ax_list, pts, stem, lab, h, v, title=None):
    for a, (hh, vv) in zip(ax_list, [(1, 2), (1, 0)]):
        a.scatter(pts[stem, hh], pts[stem, vv], s=0.8, c=STEM_COL, linewidths=0)
        um = (~stem) & (lab < 0)
        if um.any():
            a.scatter(pts[um, hh], pts[um, vv], s=0.8, c=UNASSIGNED_COL, linewidths=0)
        for l in range(int(lab.max()) + 1):
            m = lab == l
            if m.any():
                a.scatter(pts[m, hh], pts[m, vv], s=0.8, c=PALETTE[l % len(PALETTE)], linewidths=0)
        a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    if title:
        ax_list[0].set_title(title, fontsize=9)


def plant_png(pts, stem, lab, path, title):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
    draw(ax, pts, stem, lab, 1, 2)
    ax[0].set_title("side view"); ax[1].set_title("top view")
    fig.suptitle(title, fontsize=11); fig.tight_layout()
    fig.savefig(path, dpi=110); plt.close(fig)


def montage(items, path, title, ncol=6):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nrow = int(np.ceil(len(items) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 3.3 * nrow))
    axes = np.atleast_2d(axes)
    for a, (nm, pts, stem, lab) in zip(axes.ravel(), items):
        draw([a], pts, stem, lab, 1, 2)
        a.set_title(f"{nm}  {int(lab.max()) + 1} leaves", fontsize=9)
    for a in axes.ravel()[len(items):]:
        a.axis("off")
    fig.suptitle(title, fontsize=13); fig.tight_layout()
    fig.savefig(path, dpi=110); plt.close(fig)


# ─────────────────────────────────────────────────────────────────
#  cloud level
# ─────────────────────────────────────────────────────────────────
def list_plants(fname):
    d = R.RESULTS / "instances" / Path(fname).stem
    return sorted(d.glob("plant_[0-9][0-9].ply"))


def load_cloud_plants(fname, cfg):
    """Only plants that step 4 listed in plant_summary.csv (older stale
    plant files can sit in the folder)."""
    d = R.RESULTS / "instances" / Path(fname).stem
    n_valid = len(list(csv.DictReader(open(d / "plant_summary.csv"))))
    out = []
    for p in list_plants(fname)[:n_valid]:
        pts, stem = load_plant(p)
        out.append((p.stem, pts, stem))
    return out


def run_cloud(fname, cfg, write=True, plants=None, verbose=True):
    t0 = time.time()
    plants = plants or load_cloud_plants(fname, cfg)
    outdir = R.RESULTS / "leaves" / cfg["method"] / Path(fname).stem
    results, rows, items = {}, [], []
    for nm, pts, stem in plants:
        res = segment_plant(pts, stem, cfg)
        stem = res["stem2"]
        res["pts"], res["stem"] = pts, stem
        results[nm] = res
        base_z = float(pts[:, 2].min())
        tab = leaf_table(pts, stem, res, cfg, base_z) if res["ll"].max() >= 0 else []
        for r in tab:
            rows.append({"cloud": Path(fname).stem, "plant": nm, **r})
        res["table"] = tab
        items.append((nm, pts, stem, res["lab"]))
        if write:
            lab = res["lab"]
            rgb = np.zeros((len(pts), 3), np.uint8)
            rgb[:] = (187, 187, 187)
            rgb[stem] = (90, 58, 34)
            for l in range(int(lab.max()) + 1):
                h = PALETTE[l % len(PALETTE)].lstrip("#")
                rgb[lab == l] = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
            R.write_ply(outdir / f"{nm}_leaves.ply", pts, rgb)
            if cfg["png"]:
                plant_png(pts, stem, lab, outdir / f"{nm}_leaves.png",
                          f"{Path(fname).stem} {nm} — {len(tab)} leaves "
                          f"(method {cfg['method']})")
    if write and items:
        montage(items, outdir / "_montage.png",
                f"{Path(fname).stem} — leaf instances, method {cfg['method']}")
        if rows:
            with open(outdir / "leaf_summary.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    if verbose:
        n = [len(r["table"]) for r in results.values()]
        print(f"  [{fname}] {len(results)} plants, leaves/plant "
              f"median {np.median(n) if n else 0:.0f}  [{time.time()-t0:.1f}s]")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default=CONFIG["method"], choices=["A", "B", "C", "D", "E"])
    a = ap.parse_args()
    cfg = dict(CONFIG, method=a.method)
    print("=" * 66 + f"\n STEP 5 — LEAF INSTANCES  (plan {cfg['method']})\n" + "=" * 66)
    for f in cfg["files"]:
        run_cloud(f, cfg)
    print("Done.")


if __name__ == "__main__":
    main()
