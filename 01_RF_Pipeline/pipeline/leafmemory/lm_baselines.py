"""B1: DBSCAN on leaf points of each plant (last semester's approach)."""
import numpy as np
from sklearn.cluster import DBSCAN
import lm_data as L, lm_nodes as N, lm_eval as V, lm_obs as O, lm_tracks as T
import rfpipe as R

def dbscan_labels(st, eps=0.02, min_samples=10):
    d = L.load(st); pts, cls = d["pts"], d["cls"]; assign = N.plant_assign(st)
    lab = np.full(len(pts), -1); k = 0
    for si in range(len(d["seeds"])):
        m = np.where((assign == si) & (cls != R.CLASS_STEM))[0]
        if len(m) < 800: continue
        c = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit_predict(pts[m])
        for u in np.unique(c[c >= 0]):
            mm = m[c == u]
            if len(mm) >= 150: lab[mm] = k; k += 1
    return lab

if __name__ == "__main__":
    import json
    res = {}
    for eps in (0.015, 0.02, 0.03):
        r = {st: V.score_scan(st, dbscan_labels(st, eps)) for st in L.SCANS}
        res[eps] = {st: dict(iou=round(v["mean_iou"], 3), found=v["tp"], merged=v["merged"], split=v["split"]) for st, v in r.items()}
        print(eps, res[eps], flush=True)
    json.dump(res, open(L.OUT / "baseline_B1_dbscan.json", "w"), indent=1)
