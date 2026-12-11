import warnings; warnings.filterwarnings('ignore')
import lm_memory2 as M2, lm_data as L, lm_eval as V, numpy as np
for name, prm in [('default W.3 cap n+3', {}), ('no cap', dict(use_cap=False)), ('soft cap H.8', dict(H=0.8)), ('soft cap H.7', dict(H=0.7)),
                  ('W.5 soft H.8', dict(W=0.5, H=0.8)), ('W.15 soft H.8', dict(W=0.15, H=0.8)), ('prior only W.5 nocap', dict(W=0.5, use_cap=False))]:
    o = M2.chain(prm, scans=("P2", "P3")); r = V.score_scan("P3", V.full_labels("P3", o["P3"]))
    print(f"RES {name:24s} P3 {r['mean_iou']:.3f} found {r['tp']} merged {r['merged']} split {r['split']}", flush=True)
