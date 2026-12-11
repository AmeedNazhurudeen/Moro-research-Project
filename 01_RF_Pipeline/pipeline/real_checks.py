"""
real_checks.py - UNSUPERVISED quality checks for leaf segmentation on real plants.

There are no hand-labelled leaves, so these are sanity checks (clearly NOT accuracy):

  stability   segment 4 random 75% subsamples of each plant; adjusted Rand index of the
              labelings on the points they share. A method that flips leaves when a few
              points change is unreliable.
  ribbon      per leaf: trace the midrib, measure the distance of every point to it.
              A real maize leaf is a ribbon: points should stay within ~half its width
              (<= 6 cm). 'offrib' = share of leaf points farther than 7 cm from their
              own midrib (merged leaves score high).
  split       pairs of leaves whose midribs touch end-to-start and continue in the same
              direction look like one leaf cut in two (over-segmentation).
  count       leaves per plant (mature maize at this stage: roughly 6-12 visible).

  python pipeline/real_checks.py --method D [--set k=v ...]
"""
import argparse
import ast
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step5_leaf_instances as S5

MATURE_PTS, MATURE_H = 8000, 0.35


def midrib_poly(res, l):
    L, ll, g = res["L"], res["ll"], res["g"]
    nodes = np.where(ll == l)[0]
    poly, _ = S5.midrib_of(L, nodes, res["seeds"][l], g, 0.02)
    return poly, nodes


def ribbon_stats(res):
    from scipy.spatial import cKDTree
    L, ll = res["L"], res["ll"]
    off, tot, nsplit = 0, 0, 0
    ends = []
    for l in range(int(ll.max()) + 1 if ll.max() >= 0 else 0):
        poly, nodes = midrib_poly(res, l)
        if len(poly) < 3:
            continue
        # dense polyline
        seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
        t = np.concatenate([[0], np.cumsum(seg)])
        tt = np.arange(0, t[-1], 0.01)
        dense = np.column_stack([np.interp(tt, t, poly[:, i]) for i in range(3)])
        d, _ = cKDTree(dense).query(L[nodes], k=1)
        off += int((d > 0.07).sum()); tot += len(nodes)
        ends.append((poly[0], poly[-1], poly[min(3, len(poly) - 1)] - poly[0], poly[-1] - poly[max(-4, -len(poly))]))
    # split: tip of one leaf meets the START of another, same direction
    for i, (s_i, e_i, ds_i, de_i) in enumerate(ends):
        for j, (s_j, e_j, ds_j, de_j) in enumerate(ends):
            if i == j:
                continue
            if np.linalg.norm(e_i - s_j) < 0.04 and np.linalg.norm(s_j - np.array(res["cl"](np.array([s_j[2]]))[0].tolist() + [s_j[2]])) > 0.08:
                u = de_i / max(np.linalg.norm(de_i), 1e-9); v = ds_j / max(np.linalg.norm(ds_j), 1e-9)
                if float(u @ v) > 0.8:
                    nsplit += 1
    return {"offrib": off / max(tot, 1), "split_pairs": nsplit}


def subsample_stability(plants, cfg, reps=4, frac=0.75, seed=0):
    from sklearn.metrics import adjusted_rand_score
    rng = np.random.default_rng(seed)
    scores = []
    for nm, pts, stem in plants:
        if len(pts) < MATURE_PTS:
            continue
        ref = S5.segment_plant(pts, stem, cfg)["lab"]
        for _ in range(reps):
            keep = rng.random(len(pts)) < frac
            lab = np.full(len(pts), -2)
            r = S5.segment_plant(pts[keep], stem[keep], cfg)["lab"]
            lab[keep] = r
            m = keep & (ref >= 0) & (lab >= 0)
            if m.sum() > 500:
                scores.append(adjusted_rand_score(ref[m], lab[m]))
    return float(np.mean(scores)) if scores else float("nan")


def real_report(cfg, files=None, stability=True, verbose=False):
    files = files or cfg["files"]
    allr, per = [], []
    for f in files:
        plants = S5.load_cloud_plants(f, cfg)
        for nm, pts, stem in plants:
            res = S5.segment_plant(pts, stem, cfg)
            res["pts"], res["stem"] = pts, res["stem2"]
            n = int(res["ll"].max()) + 1 if len(res["ll"]) and res["ll"].max() >= 0 else 0
            rs = ribbon_stats(res) if n else {"offrib": 0, "split_pairs": 0}
            mature = len(pts) >= MATURE_PTS and (pts[:, 2].max() - pts[:, 2].min()) >= MATURE_H
            per.append({"plant": f"{Path(f).stem[-6:]}/{nm}", "n": n, "mature": mature, **rs,
                        "orph": float((res["ll"] < 0).mean())})
        if stability:
            ari = subsample_stability([p for p in plants], cfg)
            allr.append(ari)
    mat = [p for p in per if p["mature"]]
    out = {"mature": len(mat),
           "leaves_mature_mean": round(float(np.mean([p["n"] for p in mat])), 2),
           "count_6_12": round(float(np.mean([6 <= p["n"] <= 12 for p in mat])), 3),
           "over12": sum(p["n"] > 12 for p in mat), "under6": sum(p["n"] < 6 for p in mat),
           "offrib": round(float(np.mean([p["offrib"] for p in mat])), 4),
           "split_pairs": sum(p["split_pairs"] for p in mat),
           "orphan": round(float(np.mean([p["orph"] for p in per])), 4)}
    if stability:
        out["ARI_stability"] = round(float(np.nanmean(allr)), 3)
    if verbose:
        for p in per:
            print("  ", p)
    return out, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="D")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--nostab", action="store_true")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    cfg = dict(S5.CONFIG, method=a.method)
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            v = ast.literal_eval(v)
        except Exception:
            pass
        cfg[k] = v
    out, _ = real_report(cfg, stability=not a.nostab, verbose=a.v)
    print(f"[{a.method} {' '.join(a.set)}] {out}")


if __name__ == "__main__":
    main()
