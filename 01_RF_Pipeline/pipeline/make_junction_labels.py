"""
====================================================================
 MAKE JUNCTION LABELS  (extra stem / leaf labels at the stalk junction)
====================================================================
 WHY
   The hand labels in data/4_labels barely touch the junction where
   leaves meet the stalk: only 5-10% of the "unsure" (black) points
   have a hand label within 2 cm. The forest has nothing to learn from
   there, so it hedges and calls those points unsure.

 HOW (semi-manual: sites picked and checked by eye)
   For each chosen plant (a "site") a stalk centre-line is fitted from
   the confident stem predictions (3 cm height slices, median-filtered).
   Then, with horizontal distance d from that centre-line:
        d <= STEM_R                      -> STEM  (stalk + leaf sheath)
        d >= STEM_R + MARGIN (<= 12 cm)  -> LEAF  (blade points)
        in between                       -> not labelled (safety gap)
   Only heights covered by the fitted axis are labelled. Every site
   was checked on side-view plots before it was accepted.

 CONVENTION (a decision, not ground truth!)
   STEM_R = 2.5 cm. The existing hand labels have a median stalk
   radius of 1.3-1.9 cm and 90th percentile 1.9-4.6 cm.

 FILES
   data/4_labels_extra/label_sites.json   sites + fitted axes (so the
                                          labels can be re-made without
                                          the predictions)
   data/4_labels_extra/P?-stem.ply, P?-leaf.ply     TRAIN sites
   data/4_labels_extra_TEST/P?-stem.ply, P?-leaf.ply  HELD-OUT sites
                                          (never used for training; used
                                          only to test the new model)

 RUN
   python pipeline/make_junction_labels.py --fit     # fit axes from predictions
   python pipeline/make_junction_labels.py           # (re)write label files
====================================================================
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfpipe as R
from plyfile import PlyData

STEM_R, MARGIN, LEAF_MAX = 0.025, 0.015, 0.12
EXTRA = R.ROOT / "data" / "4_labels_extra"
TEST = R.ROOT / "data" / "4_labels_extra_TEST"

# (stage, centre x, centre y, top of stalk z above ground, role)
SITES = [
    ("P2", 357660.59, 5610172.05, 0.33, "train"), ("P2", 357660.77, 5610173.71, 0.28, "train"),
    ("P2", 357660.86, 5610174.82, 0.25, "train"), ("P2", 357661.02, 5610176.34, 0.25, "train"),
    ("P2", 357660.96, 5610175.88, 0.25, "test"),
    ("P3", 357660.78, 5610173.75, 0.40, "train"), ("P3", 357660.80, 5610174.34, 0.35, "train"),
    ("P3", 357661.02, 5610176.36, 0.38, "train"), ("P3", 357661.07, 5610176.84, 0.20, "train"),
    ("P3", 357660.87, 5610174.86, 0.39, "test"),
    ("P4", 357660.65, 5610172.80, 0.50, "train"),
    ("P5", 357661.00, 5610176.37, 0.53, "train"), ("P5", 357661.03, 5610176.83, 0.54, "test"),
]


def fit_axis(pts, pred, z0, cx, cy, z_top, step=0.03):
    m = (np.abs(pts[:, 0] - cx) < 0.10) & (np.abs(pts[:, 1] - cy) < 0.10)
    idx = np.where(m)[0]; Z = pts[idx, 2] - z0
    zs, cs, c0, nsl = [], [], np.array([cx, cy]), 0
    for z in np.arange(0.0, z_top + step, step):
        nsl += 1
        q = idx[(Z >= z) & (Z < z + step)]
        q = q[pred[q] == 0]
        q = q[np.linalg.norm(pts[q, :2] - c0, axis=1) < 0.035]
        if len(q) < 12:
            continue
        c = np.median(pts[q, :2], axis=0); c0 = c
        zs.append(z + step / 2); cs.append(c)
    if len(zs) < 5:
        return None
    zs = np.array(zs); cs = np.array(cs)
    cs = np.c_[median_filter(cs[:, 0], 3, mode="nearest"), median_filter(cs[:, 1], 3, mode="nearest")]
    return zs, cs, len(zs) / nsl


def label_from_axis(pts, z0, site):
    zs = np.array(site["axis_z"]); cs = np.array(site["axis_xy"])
    cx, cy = site["cx"], site["cy"]
    m = (np.abs(pts[:, 0] - cx) < LEAF_MAX + 0.06) & (np.abs(pts[:, 1] - cy) < LEAF_MAX + 0.06)
    idx = np.where(m)[0]; Z = pts[idx, 2] - z0
    k = (Z >= zs.min() - 0.03) & (Z <= min(site["z_top"], zs.max() + 0.03))
    idx = idx[k]; Z = Z[k]
    ac = np.c_[np.interp(Z, zs, cs[:, 0]), np.interp(Z, zs, cs[:, 1])]
    d = np.linalg.norm(pts[idx, :2] - ac, axis=1)
    lab = np.full(len(idx), -1)
    lab[d <= STEM_R] = 0
    lab[(d >= STEM_R + MARGIN) & (d <= LEAF_MAX)] = 1
    return idx, lab


def main():
    fit = "--fit" in sys.argv
    EXTRA.mkdir(parents=True, exist_ok=True); TEST.mkdir(parents=True, exist_ok=True)
    spec = EXTRA / "label_sites.json"
    if fit:
        sites = []
        for st, cx, cy, zt, role in SITES:
            f = R.GDIR / R.STAGES[st]
            pts = R.cached_points(f); z0 = pts[:, 2].min()
            d = PlyData.read(R.RESULTS / "predictions" / f"{f.stem}__pred.ply")["vertex"].data
            pred = np.where(d["red"] == 150, 0, np.where(d["red"] == 60, 1, 2))
            a = fit_axis(pts, pred, z0, cx, cy, zt)
            if a is None:
                print("no axis", st, cx, cy); continue
            zs, cs, cov = a
            sites.append(dict(stage=st, cx=cx, cy=cy, z_top=zt, role=role, coverage=round(cov, 2),
                              axis_z=zs.round(4).tolist(), axis_xy=cs.round(4).tolist()))
        json.dump(dict(stem_r=STEM_R, margin=MARGIN, leaf_max=LEAF_MAX, sites=sites), open(spec, "w"))
        print("fitted", len(sites), "sites ->", spec)
    S = json.load(open(spec))["sites"]
    acc = {}   # (role, stage, cls) -> list of xyz
    for s in S:
        f = R.GDIR / R.STAGES[s["stage"]]
        pts = R.cached_points(f); z0 = pts[:, 2].min()
        idx, lab = label_from_axis(pts, z0, s)
        for cls, nm in ((0, "stem"), (1, "leaf")):
            acc.setdefault((s["role"], s["stage"], nm), []).append(pts[idx[lab == cls]])
        print(f"  {s['role']:<5} {s['stage']} ({s['cx']:.2f},{s['cy']:.2f})  stem {int((lab==0).sum()):>5}  leaf {int((lab==1).sum()):>5}")
    for (role, st, nm), arrs in acc.items():
        xyz = np.vstack(arrs)
        out = (EXTRA if role == "train" else TEST) / f"{st}-{nm}.ply"
        v = np.zeros(len(xyz), dtype=[("x", "f8"), ("y", "f8"), ("z", "f8")])
        v["x"], v["y"], v["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        from plyfile import PlyElement, PlyData as PD
        PD([PlyElement.describe(v, "vertex")], text=False).write(str(out))
    tot = {k: sum(len(a) for a in v) for k, v in acc.items()}
    print("totals:", tot)


if __name__ == "__main__":
    main()
