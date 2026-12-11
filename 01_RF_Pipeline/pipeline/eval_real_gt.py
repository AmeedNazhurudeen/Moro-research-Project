"""
eval_real_gt.py - score leaf-segmentation methods on the REAL hand-segmented leaves (P2..P5).

  python pipeline/eval_real_gt.py --method D [--set key=value ...] [--stages P2 P3]

Per scan: find the plants that hold hand labels, segment each one with the chosen method, score against the
hand leaves (Hungarian-matched IoU, precision / recall @ IoU 0.5, merged / split counts).
"""
import argparse
import ast
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfpipe as R
import real_gt as G
import step5_leaf_instances as S5

_plants = {}
CLEAN = True      # score on clean hand labels (see real_gt.clean_gt)


def plants_for(st):
    if st not in _plants:
        _plants[st] = G.labelled_plants(st)
    return _plants[st]


def segment_scan(st, cfg, seg_fn=None):
    """returns per-point predicted leaf id over the whole scan (-1 = none) for the labelled plants only."""
    pts, pred, gt = G.load_scan(st)
    out = np.full(len(pts), -1)
    off = 0
    for p in plants_for(st):
        ix = p["idx"]
        P = pts[ix]
        stem = pred[ix] == R.CLASS_STEM
        if seg_fn is not None:
            lab = seg_fn(P, stem, cfg, ix, st)
        else:
            lab = S5.segment_plant(P, stem, cfg)["lab"]
        ok = lab >= 0
        out[ix[ok]] = lab[ok] + off
        off += int(lab.max()) + 1 if ok.any() else 0
    return out


def evaluate(cfg, stages=G.STAGES, seg_fn=None, verbose=True):
    rows = {}
    for st in stages:
        pts, pred, gt = G.load_scan(st)
        pl = segment_scan(st, cfg, seg_fn)
        mask = np.zeros(len(pts), bool)
        for p in plants_for(st):
            mask[p["idx"]] = True
        r = G.score(np.where(mask, pl, -1), np.where(mask, G.clean_gt(gt) if CLEAN else gt, -1))
        rows[st] = r
        if verbose:
            print(f"   {st}: gt {r['gt_leaves']:2d} pred {r['pred_leaves']:2d}  mean IoU {r['mean_iou']:.3f}  "
                  f"P {r['precision']:.2f} R {r['recall']:.2f}  found {r['tp']}/{r['gt_leaves']}  merged {r['merged']} split {r['split']}", flush=True)
    return rows


def summary(rows):
    ious = [x for r in rows.values() for x in r["ious"]]
    tp = sum(r["tp"] for r in rows.values())
    gtn = sum(r["gt_leaves"] for r in rows.values())
    pn = sum(r["pred_leaves"] for r in rows.values())
    return dict(leaves=gtn, mean_iou=round(float(np.mean(ious)), 3), found=tp,
                recall=round(tp / gtn, 3), precision=round(tp / max(pn, 1), 3),
                merged=sum(r["merged"] for r in rows.values()), split=sum(r["split"] for r in rows.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="D")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--stages", nargs="*", default=G.STAGES)
    a = ap.parse_args()
    cfg = dict(S5.CONFIG, method=a.method)
    if a.method in ("A", "B", "C"):
        cfg["min_leaf_pts"] = 150
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            v = ast.literal_eval(v)
        except Exception:
            pass
        cfg[k] = v
    t = time.time()
    print(f"[{a.method} {' '.join(a.set)}]")
    rows = evaluate(cfg, a.stages)
    print("  ALL:", summary(rows), f"({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
