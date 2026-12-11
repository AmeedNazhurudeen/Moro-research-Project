"""
====================================================================
 Segment 2 — does spatial smoothing help?
====================================================================

 WHY THIS IS EVALUATED SEPARATELY
   The classifier decides each point on its own, with no knowledge
   that its neighbours exist. Real plant parts are spatially
   coherent -- a single stem-coloured point in the middle of a leaf
   blade is certainly an error. Smoothing exploits that.

   It cannot be measured on a matrix of labelled rows, because a
   labelled point's neighbours are mostly unlabelled. So each fold
   here predicts the ENTIRE held-out cloud, smooths over the real 3D
   neighbourhood, and only then scores the labelled subset.

 TWO VARIANTS
   hard  majority vote over the k nearest neighbours' final labels
   soft  average the class probabilities over the k nearest
         neighbours, then take the argmax. Gentler, because an
         uncertain point contributes proportionally instead of
         casting a full vote.

 RUN
   python Script/11_tune_smoothing.py
====================================================================
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rf_common as rf
import seg2_lib as S

KS = (20, 50, 100)
STAGES_ALL = ["P1", "P2", "P3", "P4", "P5"]
TEST_STAGES = ["P2", "P3", "P5"]
TREES = 120
LOG = S.SEG_ROOT / "smoothing_log.csv"


def make_clf():
    from sklearn.ensemble import ExtraTreesClassifier
    return ExtraTreesClassifier(
        n_estimators=TREES, max_depth=20, min_samples_leaf=4,
        max_features="log2", class_weight={0: 3.0, 1: 1.0},
        random_state=42, n_jobs=-1)


def labelled_index(pts, stage):
    """Row indices into the cloud that carry a hand label, plus truth."""
    idxs, ys = [], []
    for cls, nm in [(rf.CLASS_STEM, "stem"), (rf.CLASS_LEAF, "leaf")]:
        lp = S.LABEL_DIR / f"{stage}-{nm}.ply"
        if not lp.exists():
            continue
        i, _, _ = rf.match_indices(pts, rf.load_ply_xyz(lp))
        idxs.append(i)
        ys.append(np.full(len(i), cls, dtype=int))
    return np.concatenate(idxs), np.concatenate(ys)


def score(y_true, y_pred, ids):
    from sklearn.metrics import accuracy_score, confusion_matrix
    cm = confusion_matrix(y_true, y_pred, labels=ids)
    iou, miou = rf.iou_scores(cm, ids)
    return accuracy_score(y_true, y_pred), iou.get("stem", np.nan), miou


def main():
    from scipy.spatial import cKDTree

    X, y, stage = S.build_set(KS)
    ids = sorted(np.unique(y))

    # soft voting beat hard at every k in the first sweep, and the trend
    # was still improving at k=24, so probe further out
    configs = [("none", 0, 0, "")]
    for k in (96, 128, 192, 256, 384):
        configs.append((f"soft_k{k}", k, 1, "soft"))
    for k in (96, 128):
        configs.append((f"soft_k{k}_r2", k, 2, "soft"))

    results = {c[0]: {"acc": [], "stem": [], "miou": []} for c in configs}

    for st in TEST_STAGES:
        t0 = time.time()
        print(f"\n=== hold out {st} ===", flush=True)
        m = stage == st
        clf = make_clf()
        clf.fit(X[~m], y[~m])

        cloud = S.GDIR / S.GSTAGES[st]
        pts = S.cached_points(cloud)
        Xf = S.cached_features(cloud, KS)
        proba = clf.predict_proba(Xf)

        li, ytrue = labelled_index(pts, st)
        tree = cKDTree(pts)

        # neighbour index reused across configs, biggest k once
        maxk = max(c[1] for c in configs) or 1
        _, nidx = tree.query(pts, k=maxk, workers=-1)

        for name, k, rounds, mode in configs:
            if k == 0:
                lab = np.array([ids[i] for i in proba.argmax(axis=1)])
            elif mode == "soft":
                P = proba.copy()
                for _ in range(rounds):
                    P = P[nidx[:, :k]].mean(axis=1)
                lab = np.array([ids[i] for i in P.argmax(axis=1)])
            else:
                lab = np.array([ids[i] for i in proba.argmax(axis=1)])
                for _ in range(rounds):
                    nb = lab[nidx[:, :k]]
                    sv = (nb == rf.CLASS_STEM).sum(axis=1)
                    lv = (nb == rf.CLASS_LEAF).sum(axis=1)
                    lab = np.where(sv > lv, rf.CLASS_STEM, rf.CLASS_LEAF)

            a, s_, mi = score(ytrue, lab[li], ids)
            results[name]["acc"].append(a)
            results[name]["stem"].append(s_)
            results[name]["miou"].append(mi)
            print(f"   {name:<12} acc {a:.4f}  stem {s_:.4f}  mIoU {mi:.4f}", flush=True)
        print(f"   [{time.time()-t0:.1f}s]", flush=True)

    print("\n" + "=" * 60)
    print(" MEAN ACROSS HELD-OUT STAGES")
    print("=" * 60)
    rows = []
    for name, _, _, _ in configs:
        r = results[name]
        if not r["acc"]:
            continue
        row = {"config": name,
               "acc": round(float(np.mean(r["acc"])), 4),
               "stem_iou": round(float(np.nanmean(r["stem"])), 4),
               "miou": round(float(np.nanmean(r["miou"])), 4)}
        rows.append(row)
        print(f"  {name:<12} acc {row['acc']:.4f}   stem {row['stem_iou']:.4f}   mIoU {row['miou']:.4f}")

    rows.sort(key=lambda r: -r["stem_iou"])
    print(f"\n  best by stem IoU: {rows[0]['config']}  ({rows[0]['stem_iou']})")

    S.SEG_ROOT.mkdir(parents=True, exist_ok=True)
    with open(LOG, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["config", "acc", "stem_iou", "miou"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"  log -> {LOG.name}")


if __name__ == "__main__":
    main()
