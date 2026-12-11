"""
 12_loso_experiments.py — Task B: improve the stem/leaf model, judged ONLY on
 leave-one-stage-out (LOSO, folds P2/P3/P5, smoothed, labelled points).
 The random split is never used for a decision.

 Every experiment appends one row to results/reports/tuning_log.csv.

   python pipeline/tuning/12_loso_experiments.py <experiment> [<experiment> ...]
   experiments: baseline  colfeat  rf  hgb  smooth  ...  (see EXPERIMENTS)
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rfpipe as R

LOG = R.RESULTS / "reports" / "tuning_log.csv"
LOSO = ["P2", "P3", "P5"]
SEED = 42


# ─────────────────────────────────────────────────────────────────
#  extra, label-free, per-cloud features
# ─────────────────────────────────────────────────────────────────
EXTRA_NAMES = ["col_rel_h", "col_axis_dist", "col_zrange", "col_density_ratio"]


def column_features(pts):
    """
    Features about the vertical COLUMN a point sits in (5 cm xy cells, pooled
    over 3x3 cells = 15 cm). They need no labels and no plant instances.
      col_rel_h         height above ground / tallest point in the column
      col_axis_dist     horizontal distance to the column's LOW-point centroid
                        (low points are mostly stalk) -> stem-axis distance
      col_zrange        vertical extent of the column
      col_density_ratio points in the column / points in the 15 cm neighbours
    """
    hag = pts[:, 2] - pts[:, 2].min()
    cs = 0.05
    ij = np.floor((pts[:, :2] - pts[:, :2].min(axis=0)) / cs).astype(np.int64)
    nx, ny = ij[:, 0].max() + 3, ij[:, 1].max() + 3
    ij += 1
    flat = ij[:, 0] * ny + ij[:, 1]
    size = nx * ny

    def grid(vals, op):
        g = np.zeros(size) if op == "sum" else np.full(size, -np.inf)
        if op == "sum":
            np.add.at(g, flat, vals)
        else:
            np.maximum.at(g, flat, vals)
        return g.reshape(nx, ny)

    def pool(g, op="sum"):
        out = np.full_like(g, 0.0 if op == "sum" else -np.inf)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                sh = np.roll(np.roll(g, dx, 0), dy, 1)
                out = out + sh if op == "sum" else np.maximum(out, sh)
        return out

    cnt = grid(np.ones(len(pts)), "sum")
    zmax = pool(grid(hag, "max"), "max")
    zmin_g = grid(-hag, "max"); zmin = -pool(zmin_g, "max")
    low = hag < (np.percentile(hag, 5) + 0.25)
    lw = np.zeros(size); lx = np.zeros(size); ly = np.zeros(size)
    np.add.at(lw, flat[low], 1.0)
    np.add.at(lx, flat[low], pts[low, 0]); np.add.at(ly, flat[low], pts[low, 1])
    lw, lx, ly = (pool(a.reshape(nx, ny)) for a in (lw, lx, ly))
    cnt_p = pool(cnt)

    i0, i1 = ij[:, 0], ij[:, 1]
    zm = zmax[i0, i1]
    rel = np.where(zm > 1e-6, hag / np.maximum(zm, 1e-6), 0.0)
    w = lw[i0, i1]
    cx = np.where(w > 0, lx[i0, i1] / np.maximum(w, 1), pts[:, 0])
    cy = np.where(w > 0, ly[i0, i1] / np.maximum(w, 1), pts[:, 1])
    axis_d = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    zr = zm - zmin[i0, i1]
    dens = cnt[i0, i1] / np.maximum(cnt_p[i0, i1], 1)
    return np.column_stack([rel, axis_d, zr, dens])


def cached_extra(path):
    c = R.CACHE / f"{Path(path).stem}__col_v1.npy"
    if c.exists():
        return np.load(c)
    X = column_features(R.cached_points(path))
    np.save(c, X)
    return X


# ─────────────────────────────────────────────────────────────────
#  data
# ─────────────────────────────────────────────────────────────────
_DATA = {}


def stage_data(st, ks, extra):
    key = (st, tuple(ks), extra)
    if key in _DATA:
        return _DATA[key]
    cloud = R.GDIR / R.STAGES[st]
    pts = R.cached_points(cloud)
    X = R.cached_features(cloud, ks)
    if extra:
        X = np.hstack([X, cached_extra(cloud)])
    idx, ys = [], []
    for cls, nm in [(R.CLASS_STEM, "stem"), (R.CLASS_LEAF, "leaf")]:
        lp = R.LABEL_DIR / f"{st}-{nm}.ply"
        if lp.exists():
            i, _, _ = R.match_indices(pts, R.load_ply_xyz(lp))
            idx.append(i); ys.append(np.full(len(i), cls, int))
    _DATA[key] = (pts, X, np.concatenate(idx), np.concatenate(ys))
    return _DATA[key]


def make_model(kind, **kw):
    from sklearn.ensemble import (ExtraTreesClassifier, RandomForestClassifier,
                                  HistGradientBoostingClassifier)
    cw = kw.pop("class_weight", {0: 3.0, 1: 1.0})
    if kind == "et":
        p = dict(n_estimators=200, max_depth=20, min_samples_leaf=4, max_features="log2")
        p.update(kw)
        return ExtraTreesClassifier(class_weight=cw, random_state=SEED, n_jobs=-1, **p)
    if kind == "rf":
        p = dict(n_estimators=200, max_depth=20, min_samples_leaf=4, max_features="log2")
        p.update(kw)
        return RandomForestClassifier(class_weight=cw, random_state=SEED, n_jobs=-1, **p)
    if kind == "hgb":
        p = dict(max_iter=300, learning_rate=0.08, max_depth=8, l2_regularization=1.0)
        p.update(kw)
        return HistGradientBoostingClassifier(class_weight=cw, random_state=SEED, **p)
    raise ValueError(kind)


def loso(kind="et", ks=R.SCALES, extra=False, smooth_k=96, rounds=1,
         cache_proba=None, model_kw=None, stems_cleanup=None):
    """Returns dict of LOSO numbers (smoothed, labelled points)."""
    from sklearn.metrics import confusion_matrix, accuracy_score
    ids = [0, 1]
    per = []
    for st in LOSO:
        key = (kind, tuple(ks), extra, str(sorted((model_kw or {}).items())), st)
        pts, X, li, yl = stage_data(st, ks, extra)
        if cache_proba is not None and key in cache_proba:
            P = cache_proba[key]
        else:
            Xtr, ytr = [], []
            for s2 in R.STAGES:
                if s2 == st:
                    continue
                p2, X2, l2, y2 = stage_data(s2, ks, extra)
                Xtr.append(X2[l2]); ytr.append(y2)
            m = make_model(kind, **(model_kw or {}))
            m.fit(np.vstack(Xtr), np.concatenate(ytr))
            P = m.predict_proba(X)
            if cache_proba is not None:
                cache_proba[key] = P
        Ps = R.smooth_proba(pts, P, k=smooth_k, rounds=rounds)
        pred = Ps.argmax(axis=1)
        if stems_cleanup:
            pred = stems_cleanup(pts, pred, Ps)
        cm = confusion_matrix(yl, pred[li], labels=ids)
        iou, mi = R.iou_scores(cm, ids)
        per.append((iou["stem"], iou["leaf"], mi, accuracy_score(yl, pred[li])))
    a = np.array(per)
    return {"loso_stem_iou": a[:, 0].mean(), "loso_leaf_iou": a[:, 1].mean(),
            "loso_miou": a[:, 2].mean(), "loso_acc": a[:, 3].mean(),
            "per_stage_stem": [round(x, 3) for x in a[:, 0]]}


def log(name, algo, ks, nfeat, res, secs, note=""):
    cols = ["experiment", "scales", "n_features", "n_labelled", "split_acc", "split_stem_iou",
            "split_leaf_iou", "split_miou", "loso_acc", "loso_stem_iou", "loso_miou",
            "seconds", "algo"]
    row = {"experiment": name, "scales": str(tuple(ks)), "n_features": nfeat,
           "loso_acc": round(res["loso_acc"], 4), "loso_stem_iou": round(res["loso_stem_iou"], 4),
           "loso_miou": round(res["loso_miou"], 4), "seconds": round(secs, 1), "algo": algo}
    with open(LOG, newline="") as fh:
        have = next(csv.reader(fh))
    with open(LOG, "a", newline="") as fh:
        csv.DictWriter(fh, fieldnames=have, extrasaction="ignore").writerow(row)
    print(f"{name:<34} stem {res['loso_stem_iou']:.4f}  leaf {res['loso_leaf_iou']:.4f}  "
          f"mIoU {res['loso_miou']:.4f}  acc {res['loso_acc']:.4f}  "
          f"per-stage stem {res['per_stage_stem']}  [{secs:.0f}s]")


PROBA = {}


def run(name, kind="et", extra=False, ks=R.SCALES, **kw):
    t0 = time.time()
    res = loso(kind, ks, extra, cache_proba=PROBA, **kw)
    nf = 14 * len(ks) + (len(EXTRA_NAMES) if extra else 0)
    log(name, {"et": "ET", "rf": "RF", "hgb": "HGB"}[kind], ks, nf, res, time.time() - t0)
    return res


if __name__ == "__main__":
    what = sys.argv[1:] or ["baseline"]
    for w in what:
        if w == "baseline":
            run("B_baseline_et_reproduce")
        elif w == "colfeat":
            run("B_et_plus_column_feats", extra=True)
        elif w == "rf":
            run("B_rf_colfeats", kind="rf", extra=True)
        elif w == "hgb":
            run("B_hgb_colfeats", kind="hgb", extra=True)
        elif w == "smooth":
            for k, r in [(64, 1), (128, 1), (96, 2), (160, 1)]:
                run(f"B_colfeats_smooth_k{k}_r{r}", extra=True, smooth_k=k, rounds=r)
        elif w == "weights":
            for sw in (1.0, 2.0, 5.0):
                run(f"B_colfeats_stemw{sw}", extra=True, model_kw={"class_weight": {0: sw, 1: 1.0}})
        elif w == "rf2":
            run("B_rf_colfeats_smooth_k96_r2", kind="rf", extra=True, rounds=2)
            def cleanup(min_pts):
                def f(pts, pred, Ps):
                    from sklearn.cluster import DBSCAN
                    st = np.where(pred == 0)[0]
                    if len(st) == 0:
                        return pred
                    lab = DBSCAN(eps=0.05, min_samples=5, n_jobs=-1).fit_predict(pts[st])
                    cnt = np.bincount(lab[lab >= 0], minlength=lab.max() + 1) if (lab >= 0).any() else []
                    bad = (lab < 0) | np.isin(lab, [c for c, n in enumerate(cnt) if n < min_pts])
                    out = pred.copy(); out[st[bad]] = 1
                    return out
                return f
            for mp in (60, 150):
                t0 = time.time()
                res = loso("rf", R.SCALES, True, rounds=2, cache_proba=PROBA, stems_cleanup=cleanup(mp))
                log(f"B_rf_colfeats_r2_stemcleanup{mp}", "RF", R.SCALES, 60, res, time.time() - t0)
        elif w == "depth":
            run("B_colfeats_depthNone_leaf2", extra=True, model_kw={"max_depth": None, "min_samples_leaf": 2})
            run("B_colfeats_mf_sqrt", extra=True, model_kw={"max_features": "sqrt"})
