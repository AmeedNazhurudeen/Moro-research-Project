"""M7 scoring: same protocol as eval_real_gt (clean hand leaves, labelled plants, Hungarian IoU)."""
import sys
from pathlib import Path
import numpy as np
import lm_data as L
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import real_gt as G
import eval_real_gt as E


def full_labels(st, obs):
    d = L.load(st); lab = np.full(len(d["pts"]), -1); k = 0
    for ti, o in obs.items():
        for lf in o["leaves"]:
            lab[lf["gidx"]] = k; k += 1
    return lab


def score_scan(st, lab):
    d = L.load(st); gt = G.clean_gt(d["gt"])
    mask = np.zeros(len(lab), bool)
    for pl in E.plants_for(st): mask[pl["idx"]] = True
    return G.score(np.where(mask, lab, -1), np.where(mask, gt, -1))


def summarize(rows):
    return E.summary(rows)


if __name__ == "__main__":
    import lm_obs as O
    rows = {}
    for st in L.SCANS:
        obs = O.observe(st)
        rows[st] = score_scan(st, full_labels(st, obs))
        r = rows[st]; print(st, round(r["mean_iou"], 3), "found", r["tp"], "merged", r["merged"], "split", r["split"])
    print(summarize(rows))
