"""
leaf_learn.py - Plan E: method D with a LEARNED TIP VERIFIER.

Method D finds leaf tips as persistent peaks of the distance from the stalk. One fixed persistence threshold
cannot suit every growth stage: on the real hand-labelled leaves a low threshold (6 cm) repairs young plants
(P2) and a high one (20 cm) repairs mature plants (P5). Plan E therefore

  1. generates GENEROUS tip candidates (persistence >= 3 cm), and
  2. asks a small classifier "is this peak a real leaf tip, or a spurious extra peak inside one leaf?",
     using shape and position features that do not depend on the growth stage.

Training labels come from the hand-segmented leaves (data/4_labels/P*-leaf.ply, real) and optionally from
synthetic plants with exact leaf ids. For a hand-labelled leaf the candidate farthest from the stalk is the
real tip (positive); every other candidate inside the same hand leaf is spurious (negative).

Everything downstream (midribs, random walker, clean-up) is unchanged.
"""
import numpy as np
from scipy.spatial import cKDTree

FEATURES = ["persistence", "D_tip", "pers_over_D", "pers_over_Dmax", "D_over_Dmax", "height_above_base",
            "height_rel", "radial", "radial_rel", "straightness", "vert_frac", "surf_var", "normal_z",
            "rank_D", "n_cand", "plant_h", "Dmax", "pers_rank"]


def tip_features(ctx, cands):
    L, D, cl, roots = ctx["L"], ctx["D"], ctx["cl"], ctx["roots"]
    N = ctx["N"]
    fin = np.isfinite(D)
    Dmax = float(D[fin].max()) if fin.any() else 1.0
    zmin, zmax = float(L[:, 2].min()), float(L[:, 2].max())
    h = max(zmax - zmin, 1e-3)
    nodes = np.array([c[0] for c in cands], int)
    pers = np.array([min(c[1], 5.0) for c in cands], float)
    Dt = D[nodes]
    c_xy = cl(L[nodes, 2])
    rad = np.linalg.norm(L[nodes, :2] - c_xy, axis=1)
    # straightness: distance from the nearest root to the tip divided by the along-leaf distance
    rt = cKDTree(L[roots])
    dr, ir = rt.query(L[nodes], k=1)
    straight = dr / np.maximum(Dt, 1e-6)
    dz = L[nodes, 2] - L[roots[ir], 2]
    vert = np.abs(dz) / np.maximum(dr, 1e-6)
    order = np.argsort(-Dt)
    rank = np.empty(len(nodes)); rank[order] = np.arange(len(nodes))
    prank = np.empty(len(nodes)); prank[np.argsort(-pers)] = np.arange(len(nodes))
    # local surface variation at the tip (cheap proxy: 1 - |normal . normal of neighbours|)
    tree = cKDTree(L)
    _, nb = tree.query(L[nodes], k=min(12, len(L)))
    sv = 1.0 - np.abs((N[nb] * N[nodes][:, None, :]).sum(axis=2)).mean(axis=1)
    X = np.column_stack([
        pers, Dt, pers / np.maximum(Dt, 1e-6), pers / Dmax, Dt / Dmax, L[nodes, 2] - zmin,
        (L[nodes, 2] - zmin) / h, rad, rad / max(Dmax, 1e-6), straight, np.clip(vert, 0, 10), sv, np.abs(N[nodes, 2]),
        rank, np.full(len(nodes), len(nodes)), np.full(len(nodes), h), np.full(len(nodes), Dmax), prank])
    return X


def label_candidates(ctx, cands, P, gtP):
    """+1 / 0 / -1 (unknown) per candidate from a labelled plant. P, gtP: all plant points and their hand leaf ids."""
    L, D = ctx["L"], ctx["D"]
    nodes = np.array([c[0] for c in cands], int)
    _, ix = cKDTree(P).query(L[nodes], k=1)
    g = gtP[ix]
    y = np.full(len(nodes), -1)
    for u in np.unique(g[g >= 0]):
        m = np.where(g == u)[0]
        best = m[np.argmax(D[nodes[m]])]
        y[m] = 0
        y[best] = 1
    return y


class Collector:
    """tip_selector that records labelled candidate features and keeps every candidate."""

    def __init__(self, P, gtP, tag):
        self.P, self.gtP, self.tag = P, gtP, tag
        self.X, self.y = None, None

    def __call__(self, ctx, cands):
        if cands:
            X = tip_features(ctx, cands)
            y = label_candidates(ctx, cands, self.P, self.gtP)
            self.X, self.y = X, y
        return cands


def make_selector(model, thr=0.5, min_keep=1):
    def sel(ctx, cands):
        if not cands:
            return cands
        X = tip_features(ctx, cands)
        p = model.predict_proba(X)[:, 1]
        keep = [c for c, pi in zip(cands, p) if pi >= thr]
        if len(keep) < min_keep:
            keep = [cands[int(np.argmax(p))]]
        return keep
    return sel


def fit_model(X, y, w=None, kind="rf", seed=0):
    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "rf":
        m = RandomForestClassifier(n_estimators=400, min_samples_leaf=2, max_depth=8, class_weight="balanced_subsample",
                                   random_state=seed, n_jobs=-1)
        m.fit(X, y, sample_weight=w)
    elif kind == "hgb":
        m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.08, max_iter=150, class_weight="balanced", random_state=seed)
        m.fit(X, y, sample_weight=w)
    else:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000))
        m.fit(X, y, logisticregression__sample_weight=w)
    return m
