"""Per-leaf paired comparison plain E vs LeafMemory v2 on all fair scans (P3, P4, P5) + plausibility of leaf counts."""
import warnings; warnings.filterwarnings('ignore')
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lm_memory2 as M2, lm_data as L, lm_eval as V
import real_gt as G, eval_real_gt as E


def per_leaf(st, obs):
    d = L.load(st); gt = G.clean_gt(d["gt"]); mask = np.zeros(len(gt), bool)
    for pl in E.plants_for(st): mask[pl["idx"]] = True
    lab = np.where(mask, V.full_labels(st, obs), -1); out = {}
    for i in [i for i in np.unique(gt[mask]) if i >= 0]:
        g = (gt == i) & mask; best = 0
        pl, c = np.unique(lab[g & (lab >= 0)], return_counts=True)
        for p, cc in zip(pl, c):
            best = max(best, cc / (g.sum() + ((lab == p) & (gt >= 0)).sum() - cc))
        out[(st, int(i))] = best
    return out

plain = {s: M2.plain(s) for s in L.SCANS}; v2 = M2.chain(dict(H=0.8))
a, b = {}, {}
for st in ("P3", "P4", "P5"):
    a.update(per_leaf(st, plain[st])); b.update(per_leaf(st, v2[st]))
k = sorted(a); da = np.array([b[x] - a[x] for x in k])
win, loss, tie = int((da > 0.02).sum()), int((da < -0.02).sum()), int((abs(da) <= 0.02).sum())
rng = np.random.default_rng(0); bs = [rng.choice(da, len(da)).mean() for _ in range(5000)]
res = dict(n_leaves=len(k), mean_plain=float(np.mean([a[x] for x in k])), mean_v2=float(np.mean([b[x] for x in k])), mean_diff=float(da.mean()),
           ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], wins=win, losses=loss, ties=tie,
           plants_over_16_leaves=dict(plain=int(sum(len(v["leaves"]) > 16 for st in ("P4", "P5") for v in plain[st].values())),
                                      v2=int(sum(len(v["leaves"]) > 16 for st in ("P4", "P5") for v in v2[st].values()))),
           max_leaves_per_plant=dict(plain=int(max(len(v["leaves"]) for st in ("P4", "P5") for v in plain[st].values())), v2=int(max(len(v["leaves"]) for st in ("P4", "P5") for v in v2[st].values()))))
print("RES", json.dumps(res)); json.dump(res, open(L.OUT / "v2_paired.json", "w"), indent=1)
