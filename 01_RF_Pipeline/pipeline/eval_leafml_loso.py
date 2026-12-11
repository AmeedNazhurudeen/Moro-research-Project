"""
eval_leafml_loso.py - the earlier learned method (leaf_ml.py: random-forest edge classifier + connected
components) scored with the SAME real-label protocol as the other methods: clean hand leaves, labelled plants,
Hungarian-matched IoU, leave-one-scan-out.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfpipe as R
import real_gt as G
import eval_real_gt as E
import leaf_ml as LM


def main(thresholds=(0.5, 0.85, 0.93)):
    D = {st: LM.build(st) for st in G.STAGES}
    for st in G.STAGES:       # use the same clean hand labels as every other method
        pts, pred, gt = G.load_scan(st)
        gc = G.clean_gt(gt)
        D[st]["seg"] = gc[D[st]["nodes"]]
        sg = D[st]["seg"]; Ed = D[st]["E"]
        a, b = sg[Ed[:, 0]], sg[Ed[:, 1]]
        y = np.full(len(Ed), -1)
        ok = (a >= 0) & (b >= 0)
        y[ok] = (a[ok] == b[ok]).astype(int)
        D[st]["y"] = y
    res = {T: {} for T in thresholds}
    for hold in G.STAGES:
        tr = [s for s in G.STAGES if s != hold]
        X = np.vstack([D[s]["X"][D[s]["y"] >= 0] for s in tr])
        y = np.concatenate([D[s]["y"][D[s]["y"] >= 0] for s in tr])
        rf = LM.make_rf(200).fit(X, y)
        d = D[hold]
        p = rf.predict_proba(d["X"])[:, 1]
        pts, pred, gt = G.load_scan(hold)
        mask = np.zeros(len(pts), bool)
        for pl in E.plants_for(hold):
            mask[pl["idx"]] = True
        for T in thresholds:
            lab = LM.components(len(d["nodes"]), d["E"], p, T, min_pts=150)
            full = np.full(len(pts), -1)
            full[d["nodes"]] = lab
            res[T][hold] = G.score(np.where(mask, full, -1), np.where(mask, G.clean_gt(gt), -1))
        print("held-out", hold, {T: round(res[T][hold]["mean_iou"], 3) for T in thresholds}, flush=True)
    for T in thresholds:
        print("leaf_ml T", T, E.summary(res[T]))
    return res


if __name__ == "__main__":
    main()
