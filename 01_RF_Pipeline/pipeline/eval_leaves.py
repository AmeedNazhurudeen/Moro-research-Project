"""
====================================================================
 eval_leaves.py — score the leaf segmentation and log every run
====================================================================

 TWO KINDS OF CHECK. Never confuse them:

 REAL GROUND TRUTH  (only if data/5_leaf_labels/plantXX_leafYY.ply exist)
   leaf-count error, Hungarian-matched per-leaf IoU, precision / recall
   at IoU 0.5, mean matched IoU, merged (under-seg) and split (over-seg)
   counts.  Label files are matched to plants BY COORDINATES, so the plant
   number in the file name only groups the leaves of one plant.

 PROXY CHECKS  (used while there are no leaf labels)
   These are sanity checks, NOT accuracy.  A segmentation can pass every
   one of them and still be wrong.  Per plant / leaf:
     count_ok     mature plant has 6-12 leaves
     leaf_ok      leaf has >=150 pts, plausible midrib (0.05-1.0 m,
                  tortuosity <2.5), elongated (not a blob), and does not
                  attach to two separate stalks
     orphan_frac  share of leaf points left unassigned
   proxy_score = 0.4*count_ok + 0.4*leaf_ok + 0.2*(1-orphan_frac)

 SPLITS  odd-numbered plants = TUNE, even-numbered = REPORT (held out).
 Attempts are scored on TUNE only; REPORT is only computed with --final.

 RUN   python pipeline/eval_leaves.py --tag attempt01 --method A \
           --set att_radius=0.06 --set max_edge=0.05 [--final]
====================================================================
"""

import argparse
import ast
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfpipe as R
import step5_leaf_instances as S5

LOG = R.RESULTS / "reports" / "leaf_log.csv"
LABEL_DIR5 = R.ROOT / "data" / "5_leaf_labels"
MATURE_PTS, MATURE_H = 8000, 0.35


def plant_no(nm):
    return int(nm.split("_")[1])


# ─────────────────────────────────────────────────────────────────
#  proxy metrics
# ─────────────────────────────────────────────────────────────────
def spans_two_stems(res, cfg):
    from sklearn.cluster import DBSCAN
    from scipy.spatial import cKDTree
    pts, stem, ll = res["pts"], res["stem"], res["ll"]
    St = pts[stem]
    if len(St) < 60:
        return set()
    cl = DBSCAN(eps=0.06, min_samples=10).fit_predict(St)
    ids = [c for c in np.unique(cl) if c >= 0 and (cl == c).sum() >= 40]
    if len(ids) < 2:
        return set()
    cen = {c: St[cl == c][:, :2].mean(axis=0) for c in ids}
    keep = np.isin(cl, ids)
    tree = cKDTree(St[keep]); lab_s = cl[keep]
    d, j = tree.query(res["L"], k=1, workers=-1)
    own = np.where(d < 0.08, lab_s[j], -1)
    bad = set()
    for l in range(int(ll.max()) + 1 if ll.max() >= 0 else 0):
        o = own[(ll == l) & (own >= 0)]
        if len(o) < 20:
            continue
        u, c = np.unique(o, return_counts=True)
        big = [uu for uu, cc in zip(u, c) if cc / len(o) >= 0.25]
        if len(big) >= 2 and max(np.linalg.norm(cen[a] - cen[b]) for a in big for b in big) > 0.12:
            bad.add(l)
    return bad


def proxy_plant(res, cfg):
    pts, stem, ll, L = res["pts"], res["stem"], res["ll"], res["L"]
    h = float(pts[:, 2].max() - pts[:, 2].min())
    tab = res["table"]
    n = len(tab)
    mature = len(pts) >= MATURE_PTS and h >= MATURE_H
    two = spans_two_stems(res, cfg)
    good = 0
    reasons = {"small": 0, "midrib": 0, "blob": 0, "two_stems": 0}
    for r in tab:
        ok = True
        if r["points"] < 150:
            reasons["small"] += 1; ok = False
        if not (0.05 <= r["midrib_length_m"] <= 1.0) or r["tortuosity"] > 2.5:
            reasons["midrib"] += 1; ok = False
        if r["elongation"] < 1.5:
            reasons["blob"] += 1; ok = False
        if (r["leaf"] - 1) in two:
            reasons["two_stems"] += 1; ok = False
        good += ok
    orphan = float((ll < 0).mean()) if len(ll) else 1.0
    return {"n_leaves": n, "mature": mature,
            "count_ok": (6 <= n <= 12) if mature else None,
            "leaf_good": good, "orphan_frac": orphan, **reasons}


def proxy_summary(per_plant):
    mat = [p for p in per_plant if p["mature"]]
    count_ok = float(np.mean([p["count_ok"] for p in mat])) if mat else float("nan")
    nl = sum(p["n_leaves"] for p in per_plant)
    leaf_ok = sum(p["leaf_good"] for p in per_plant) / nl if nl else 0.0
    orphan = float(np.mean([p["orphan_frac"] for p in per_plant]))
    score = 0.4 * (0 if np.isnan(count_ok) else count_ok) + 0.4 * leaf_ok + 0.2 * (1 - orphan)
    return {"n_plants": len(per_plant), "n_mature": len(mat),
            "mean_leaves": round(float(np.mean([p["n_leaves"] for p in per_plant])), 2),
            "mean_leaves_mature": round(float(np.mean([p["n_leaves"] for p in mat])), 2) if mat else "",
            "count_ok": round(count_ok, 3), "leaf_ok": round(leaf_ok, 3),
            "orphan_frac": round(orphan, 3), "proxy_score": round(score, 4),
            "tiny": sum(p["small"] for p in per_plant), "bad_midrib": sum(p["midrib"] for p in per_plant),
            "blobs": sum(p["blob"] for p in per_plant), "two_stem": sum(p["two_stems"] for p in per_plant)}


# ─────────────────────────────────────────────────────────────────
#  real ground truth
# ─────────────────────────────────────────────────────────────────
def load_gt(all_plants):
    """{(cloud, plant): [index arrays into that plant's points]} from label files."""
    from scipy.spatial import cKDTree
    files = sorted(LABEL_DIR5.rglob("plant*_leaf*.ply")) if LABEL_DIR5.exists() else []
    if not files:
        return {}
    groups = {}
    for f in files:
        groups.setdefault(f.stem.split("_")[0], []).append(f)
    gt = {}
    for g, fs in groups.items():
        leaves = [R.load_ply_xyz(f) for f in fs]
        probe = np.vstack(leaves)
        best = None
        for key, pts in all_plants.items():
            d, _ = cKDTree(pts).query(probe, k=1)
            frac = float((d < 2e-3).mean())
            if best is None or frac > best[0]:
                best = (frac, key)
        if best and best[0] > 0.5:
            tree = cKDTree(all_plants[best[1]])
            idx = []
            for lp in leaves:
                d, i = tree.query(lp, k=1)
                idx.append(np.unique(i[d < 2e-3]))
            gt[best[1]] = idx
        else:
            print(f"  WARNING: {g} could not be matched to any plant")
    return gt


def gt_plant(lab, gt_idx):
    from scipy.optimize import linear_sum_assignment
    npred = int(lab.max()) + 1
    ng = len(gt_idx)
    pred = [np.where(lab == l)[0] for l in range(npred)]
    inter = np.zeros((ng, max(npred, 1)))
    union = np.zeros_like(inter)
    for i, gi in enumerate(gt_idx):
        for j, pj in enumerate(pred):
            c = len(np.intersect1d(gi, pj))
            inter[i, j] = c
            union[i, j] = len(gi) + len(pj) - c
    iou = inter / np.maximum(union, 1)
    if npred:
        r, c = linear_sum_assignment(-iou)
        matched = iou[r, c]
    else:
        matched = np.array([])
    tp = int((matched >= 0.5).sum())
    split = sum(1 for i in range(ng)
                if sum(inter[i, j] / len(gt_idx[i]) >= 0.2 for j in range(npred)) >= 2)
    merged = sum(1 for j in range(npred)
                 if sum(inter[i, j] / max(len(pred[j]), 1) >= 0.2 for i in range(ng)) >= 2)
    return {"gt_leaves": ng, "pred_leaves": npred, "count_err": npred - ng, "tp": tp,
            "precision": tp / npred if npred else 0.0, "recall": tp / ng if ng else 0.0,
            "mean_iou_matched": float(matched.mean()) if len(matched) else 0.0,
            "n_split": split, "n_merged": merged}


def gt_summary(rows):
    return {"n_gt_plants": len(rows),
            "count_mae": round(float(np.mean([abs(r["count_err"]) for r in rows])), 3),
            "count_bias": round(float(np.mean([r["count_err"] for r in rows])), 3),
            "precision@0.5": round(float(sum(r["tp"] for r in rows) / max(sum(r["pred_leaves"] for r in rows), 1)), 3),
            "recall@0.5": round(float(sum(r["tp"] for r in rows) / max(sum(r["gt_leaves"] for r in rows), 1)), 3),
            "mean_matched_iou": round(float(np.mean([r["mean_iou_matched"] for r in rows])), 3),
            "n_split": sum(r["n_split"] for r in rows), "n_merged": sum(r["n_merged"] for r in rows)}


# ─────────────────────────────────────────────────────────────────
_PLANTS = {}


def run_all(cfg):
    results = {}
    for f in cfg["files"]:
        if f not in _PLANTS:
            _PLANTS[f] = S5.load_cloud_plants(f, cfg)
        res = S5.run_cloud(f, cfg, write=False, plants=_PLANTS[f], verbose=False)
        for nm, r in res.items():
            results[(Path(f).stem, nm)] = r
    return results


def evaluate(cfg, results, split):
    sel = {k: r for k, r in results.items()
           if split == "all" or (plant_no(k[1]) % 2 == 1) == (split == "tune")}
    out = {"split": split}
    per = [proxy_plant(r, cfg) for r in sel.values()]
    out.update(proxy_summary(per))
    gt = load_gt({k: r["pts"] for k, r in results.items()})
    rows = [gt_plant(sel[k]["lab"], idx) for k, idx in gt.items() if k in sel]
    out["gt_available"] = bool(rows)
    if rows:
        out.update(gt_summary(rows))
    return out


def log_run(tag, cfg, ev):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": tag, "method": cfg["method"],
           **ev, "config": json.dumps({k: v for k, v in cfg.items()
                                       if k not in ("files", "png")}, sort_keys=True)}
    new = not LOG.exists()
    if not new:   # keep one consistent header: extend if columns grew
        with open(LOG, newline="") as fh:
            old = list(csv.DictReader(fh))
        cols = list(old[0].keys()) if old else []
        if any(k not in cols for k in row):
            cols = cols + [k for k in row if k not in cols]
            with open(LOG, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
                for o in old:
                    w.writerow(o)
        else:
            cols = cols
    else:
        cols = list(row)
    with open(LOG, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--method", default="A")
    ap.add_argument("--set", action="append", default=[], help="key=value override")
    ap.add_argument("--final", action="store_true", help="also score the held-out REPORT split")
    ap.add_argument("--write", action="store_true", help="write plys/pngs for this config")
    a = ap.parse_args()
    cfg = dict(S5.CONFIG, method=a.method)
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg[k] = ast.literal_eval(v)
    results = run_all(cfg)
    splits = ["tune"] + (["report"] if a.final else [])
    for sp in splits:
        ev = evaluate(cfg, results, sp)
        log_run(a.tag, cfg, ev)
        print(f"[{a.tag}] {a.method} {sp}: " + "  ".join(
            f"{k}={v}" for k, v in ev.items() if k not in ("split",)))
    if a.write:
        for f in cfg["files"]:
            S5.run_cloud(f, cfg, write=True, plants=_PLANTS[f])


if __name__ == "__main__":
    main()
