"""
exp_tipml.py - leave-one-scan-out test of the learned tip verifier (Plan E) on the REAL hand-labelled leaves.

  python pipeline/exp_tipml.py [--kind rf|hgb|lr] [--syn 24] [--thr 0.5] [--real_w 3]

For each held-out scan Pk the verifier is trained on the other three scans' hand-labelled plants (plus optional
synthetic plants), then method D with that verifier is scored on Pk. Nothing from Pk is used to train.
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfpipe as R
import real_gt as G
import eval_real_gt as E
import leaf_learn as LL
import step5_leaf_instances as S5
import synth_maize as SM

CACHE = R.RESULTS / "_eval_cache" / "tip_samples.pkl"


def collect_real(cfg):
    out = {}
    for st in G.STAGES:
        pts, pred, gt = G.load_scan(st)
        Xs, ys = [], []
        for p in E.plants_for(st):
            ix = p["idx"]
            P, gtP = pts[ix], G.clean_gt(gt)[ix]
            stem = pred[ix] == R.CLASS_STEM
            col = LL.Collector(P, gtP, st)
            S5.segment_plant(P, stem, dict(cfg, tip_selector=col))
            if col.X is not None:
                Xs.append(col.X); ys.append(col.y)
        out[st] = (np.vstack(Xs), np.concatenate(ys))
        print(f"  real {st}: {len(out[st][1])} candidates, labelled {int((out[st][1] >= 0).sum())}, "
              f"tips {int((out[st][1] == 1).sum())}", flush=True)
    return out


def collect_syn(cfg, n, seed0=40000):
    Xs, ys = [], []
    for i in range(n):
        kw = dict(noise=0.005, dense_whorl=1.6) if i % 2 else {}
        pl = SM.make_plant(seed0 + i, **kw)
        gtP = np.where(pl["kind"] == 2, pl["gt_leaf"], -1)
        col = LL.Collector(pl["pts"], gtP, "syn")
        S5.segment_plant(pl["pts"], pl["stem"], dict(cfg, tip_selector=col))
        if col.X is not None:
            Xs.append(col.X); ys.append(col.y)
    X, y = np.vstack(Xs), np.concatenate(Xs and ys)
    print(f"  synthetic: {len(y)} candidates, tips {int((y == 1).sum())}, spurious {int((y == 0).sum())}", flush=True)
    return X, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="rf")
    ap.add_argument("--syn", type=int, default=24)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--real_w", type=float, default=3.0)
    ap.add_argument("--cand", type=float, default=0.03)
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    cfg = dict(S5.CONFIG, method="D", tip_cand_persist=a.cand)
    CACHE.parent.mkdir(exist_ok=True)
    key = (a.cand, a.syn)
    if CACHE.exists() and not a.refresh:
        saved = pickle.load(open(CACHE, "rb"))
    else:
        saved = {}
    if saved.get("key") != key:
        t = time.time()
        saved = {"key": key, "real": collect_real(cfg), "syn": collect_syn(cfg, a.syn) if a.syn else None}
        pickle.dump(saved, open(CACHE, "wb"))
        print(f"collected in {time.time() - t:.0f}s")
    real, syn = saved["real"], saved["syn"]

    base = dict(S5.CONFIG, method="D")
    print("\nbaselines (fixed persistence):")
    for tp in (0.06, 0.13):
        rows = E.evaluate(dict(base, tip_persist=tp), verbose=False)
        print(f"  tip_persist {tp}: {E.summary(rows)}", flush=True)

    print(f"\nlearned verifier ({a.kind}, thr {a.thr}, real weight {a.real_w}, synthetic {a.syn}) leave-one-scan-out:")
    all_rows = {}
    for hold in G.STAGES:
        tr = [s for s in G.STAGES if s != hold]
        Xr = np.vstack([real[s][0][real[s][1] >= 0] for s in tr])
        yr = np.concatenate([real[s][1][real[s][1] >= 0] for s in tr])
        X, y, w = Xr, yr, np.full(len(yr), a.real_w)
        if syn is not None:
            m = syn[1] >= 0
            X = np.vstack([Xr, syn[0][m]]); y = np.concatenate([yr, syn[1][m]])
            w = np.concatenate([w, np.ones(int(m.sum()))])
        model = LL.fit_model(X, y, w, a.kind)
        cfg_h = dict(base, tip_selector=LL.make_selector(model, a.thr), tip_cand_persist=a.cand)
        rows = E.evaluate(cfg_h, stages=[hold], verbose=True)
        all_rows.update(rows)
    print("  ALL:", E.summary(all_rows))


if __name__ == "__main__":
    main()
