import sys, numpy as np
import lm_data as L, lm_memory as M, lm_eval as V
prm = {}
for a in sys.argv[1:]:
    k, v = a.split("="); prm[k] = (v == "True") if v in ("True", "False") else float(v)
obs = M.chain(prm)
rows = {}
for st in L.SCANS:
    rows[st] = V.score_scan(st, V.full_labels(st, obs[st]))
    r = rows[st]; print(st, round(r["mean_iou"], 3), "found", r["tp"], "merged", r["merged"], "split", r["split"], "leaves/plant", [len(v["leaves"]) for v in obs[st].values()], flush=True)
