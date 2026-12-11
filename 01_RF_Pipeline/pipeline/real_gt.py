"""
real_gt.py - evaluate leaf segmentation against the REAL hand-segmented leaves
(data/4_labels/P2..P5-leaf.ply, scalar field scalar_Original_cloud_index = leaf id).

  load_scan(stage)        points, forest labels (0 stem / 1 leaf / -1 unsure), hand-leaf id per point
  labelled_plants(stage)  the plant(s) that contain those hand-labelled leaves, as point-index arrays
  score(pred_leaf, gt)    Hungarian-matched IoU, precision / recall @ 0.5, merged / split counts

The hand labels cover only some plants of a scan. Scores are computed on the plants that hold hand
labels, counting a plant point as 'labelled' when it carries a hand leaf id.
"""
import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfpipe as R
import step4_plant_instances as S4

STAGES = ["P2", "P3", "P4", "P5"]
_cache = {}


def load_scan(st):
    if st in _cache:
        return _cache[st]
    f = R.GDIR / R.STAGES[st]
    pts = R.cached_points(f).astype(np.float64)
    d = PlyData.read(str(R.RESULTS / "predictions" / f"{f.stem}__pred.ply"))["vertex"].data
    red = d["red"]
    pred = np.where(red == 150, R.CLASS_STEM, np.where(red == 60, R.CLASS_LEAF, R.CLASS_UNKNOWN))
    gt = np.full(len(pts), -1)
    v = PlyData.read(str(R.LABEL_DIR / f"{st}-leaf.ply"))["vertex"].data
    xyz = np.column_stack([v["x"], v["y"], v["z"]])
    dist, ii = cKDTree(pts).query(xyz, k=1, workers=-1)
    ok = dist < 1e-3
    gt[ii[ok]] = v["scalar_Original_cloud_index"].astype(int)[ok]
    _cache[st] = (pts, pred, gt)
    return _cache[st]


def labelled_plants(st, min_share=0.08):
    """Plants (step-4 method, current forest labels) that hold at least min_share of the hand-labelled points."""
    pts, pred, gt = load_scan(st)
    grow = np.where(pred == R.CLASS_UNKNOWN, R.CLASS_LEAF, pred)
    seeds = S4.find_seeds(pts, grow)
    assign = S4.geodesic_assign(pts, seeds)
    tot = (gt >= 0).sum()
    out = []
    for i in range(len(seeds)):
        m = assign == i
        share = ((gt >= 0) & m).sum() / max(tot, 1)
        if share >= min_share:
            out.append(dict(plant=i, idx=np.where(m)[0], share=float(share)))
    return out


MIN_GT_PTS, MAX_GT_PTS = 300, 6000      # hand "leaves" outside this size range are label artefacts (stray bits / several leaves painted as one)


def clean_gt(gt_leaf, lo=MIN_GT_PTS, hi=MAX_GT_PTS):
    """drop hand-leaf ids with fewer than lo or more than hi labelled points (set them to -1)."""
    out = gt_leaf.copy()
    ids, cnt = np.unique(gt_leaf[gt_leaf >= 0], return_counts=True)
    for i, c in zip(ids, cnt):
        if c < lo or c > hi:
            out[gt_leaf == i] = -1
    return out


def score(pred_leaf, gt_leaf):
    """pred_leaf, gt_leaf: per-point leaf ids (-1 = none) over the same points.
    Only points that carry a hand label are scored: a predicted leaf is credited for the labelled points it
    covers, and its 'size' is its number of labelled points plus the unlabelled points inside the labelled plant
    parts that it also claims, counted as false positives only if they fall on another hand-labelled leaf."""
    m = gt_leaf >= 0
    g_ids = np.unique(gt_leaf[m])
    p_ids = np.unique(pred_leaf[pred_leaf >= 0])
    if len(p_ids) == 0:
        return dict(gt_leaves=len(g_ids), pred_leaves=0, mean_iou=0.0, precision=0.0, recall=0.0, tp=0,
                    merged=0, split=0, ious=[])
    inter = np.zeros((len(g_ids), len(p_ids)))
    gsz = np.array([(gt_leaf == g).sum() for g in g_ids], float)
    psz = np.array([((pred_leaf == p) & m).sum() for p in p_ids], float)   # predicted leaf, labelled points only
    for a, g in enumerate(g_ids):
        pg = pred_leaf[gt_leaf == g]
        for b, p in enumerate(p_ids):
            inter[a, b] = (pg == p).sum()
    union = gsz[:, None] + psz[None, :] - inter
    iou = inter / np.maximum(union, 1)
    r, c = linear_sum_assignment(-iou)
    matched = np.zeros(len(g_ids))
    matched[r] = iou[r, c]
    tp = int((matched >= 0.5).sum())
    n_pred = int((psz > 0).sum())
    merged = int(sum((inter[:, b] / np.maximum(psz[b], 1) >= 0.2).sum() >= 2 for b in range(len(p_ids))))
    split = int(sum((inter[a, :] / np.maximum(gsz[a], 1) >= 0.2).sum() >= 2 for a in range(len(g_ids))))
    return dict(gt_leaves=len(g_ids), pred_leaves=n_pred, mean_iou=float(matched.mean()),
                precision=tp / max(n_pred, 1), recall=tp / len(g_ids), tp=tp, merged=merged, split=split,
                ious=[float(x) for x in matched])


if __name__ == "__main__":
    for st in STAGES:
        pts, pred, gt = load_scan(st)
        lp = labelled_plants(st)
        print(st, "points", len(pts), "hand-labelled", int((gt >= 0).sum()), "leaves", len(np.unique(gt[gt >= 0])),
              "| plants holding labels:", [(p["plant"], len(p["idx"]), round(p["share"], 2)) for p in lp])
        for p in lp:
            ix = p["idx"]
            labelled = int((gt[ix] >= 0).sum())
            leafpts = int((pred[ix] == R.CLASS_LEAF).sum())
            print(f"   plant {p['plant']}: {len(ix):,} pts, forest-leaf {leafpts:,}, hand-labelled {labelled:,} "
                  f"({100 * labelled / max(leafpts, 1):.0f}% of its leaf points), hand leaves {len(np.unique(gt[ix][gt[ix] >= 0]))}")
