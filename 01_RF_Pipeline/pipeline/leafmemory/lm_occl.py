"""H3: delete a patch (20/35/50 %) of one hand-labelled leaf, re-segment the plant with and without memory,
check whether the leaf is still found (IoU>=0.5 vs its remaining hand points) and its midrib length vs the undamaged run."""
import json, sys
import numpy as np
import lm_data as L, lm_obs as O, lm_memory as M, lm_eval as V
import rfpipe as R, real_gt as G, eval_real_gt as E
import leaf_learn as LL
import step5_leaf_instances as S5

FR = (0.2, 0.35, 0.5)
PREV = {"P3": "P2", "P4": "P3"}


def seg(P, stem, selector):
    cfg = dict(S5.CONFIG, method="D", tip_cand_persist=S5.CONFIG["tip_cand_persist"], tip_selector=selector)
    return S5.segment_plant(P, stem, cfg)


def run(scans=("P3", "P4"), n_leaves=6, seed=0):
    rng = np.random.default_rng(seed)
    obs = M.chain()                                   # default LeafMemory chain (memory = previous date)
    out = []
    for st in scans:
        pts, pred, gt = G.load_scan(st); gtc = G.clean_gt(gt)
        model = O.verifier(st); dt = L.DAYS[st] - L.DAYS[PREV[st]]
        mem_all = M.memory_of(obs[PREV[st]])
        for pl in E.plants_for(st):
            ix = pl["idx"]
            ti = max(obs[st], key=lambda t: len(np.intersect1d(obs[st][t]["plant_idx"], ix)))
            P = pts[ix]; stem = pred[ix] == R.CLASS_STEM; g = gtc[ix]
            ids = [u for u in np.unique(g[g >= 0]) if (g == u).sum() >= 600]
            rng.shuffle(ids)
            for u in ids[:max(1, n_leaves // 2 if st == "P3" else n_leaves // 2)]:
                lm = np.where(g == u)[0]
                for f in FR:
                    anchor = P[lm[rng.integers(len(lm))]]
                    order = np.argsort(np.linalg.norm(P[lm] - anchor, axis=1))
                    kill = lm[order[:int(f * len(lm))]]
                    keep = np.ones(len(P), bool); keep[kill] = False
                    P2, st2, g2 = P[keep], stem[keep], g[keep]
                    row = dict(scan=st, plant=int(pl["plant"]), leaf=int(u), frac=f, n_pts=int(len(lm)))
                    for nm, sel in (("plain", LL.make_selector(model, 0.5)),
                                    ("memory", M.make_mem_selector(model, mem_all.get(ti, []), dt, M.PARAMS))):
                        try:
                            res = seg(P2, st2, sel); lab = res["lab"]
                        except Exception as e:
                            row[nm] = dict(found=0, iou=0.0, err=str(e)[:40]); continue
                        m = g2 == u
                        best, bi = 0.0, -1
                        for k in np.unique(lab[lab >= 0]):
                            a = lab == k; iou = (a & m).sum() / max((a | m).sum(), 1)
                            if iou > best: best, bi = iou, k
                        row[nm] = dict(found=int(best >= 0.5), iou=round(float(best), 3))
                    out.append(row); print(row, flush=True)
    json.dump(out, open(L.OUT / "occlusion_stress.json", "w"), indent=1)
    return out

if __name__ == "__main__":
    run()
