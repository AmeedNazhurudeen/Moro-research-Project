"""Pre-specified v2 setting (chosen from reasoning, P3 was insensitive): W=0.3, THR=0.5, cap = remembered + 3 but SOFT (extra tips kept if verifier p >= 0.8). Run once on P4, P5."""
import warnings; warnings.filterwarnings('ignore')
import json, numpy as np
import lm_memory2 as M2, lm_data as L, lm_eval as V
res = {}
plain = {s: M2.plain(s) for s in L.SCANS}
runs = {"plain E": plain, "v2 soft cap (H=0.8)": M2.chain(dict(H=0.8)), "v1 hard cap (old default)": M2.chain({}), "no cap, prior only": M2.chain(dict(use_cap=False))}
for name, o in runs.items():
    res[name] = {}
    for st in ("P3", "P4", "P5"):
        r = V.score_scan(st, V.full_labels(st, o[st]))
        res[name][st] = dict(iou=round(r["mean_iou"], 3), found=int(r["tp"]), merged=int(r["merged"]), split=int(r["split"]))
    print("RES", f"{name:28s}", {k: v["iou"] for k, v in res[name].items()}, "found", {k: v["found"] for k, v in res[name].items()}, flush=True)
    print("LEAVES/plant", name, {st: [len(v["leaves"]) for v in o[st].values()] for st in ("P4", "P5")}, flush=True)
json.dump(res, open(L.OUT / "v2_results.json", "w"), indent=1)
