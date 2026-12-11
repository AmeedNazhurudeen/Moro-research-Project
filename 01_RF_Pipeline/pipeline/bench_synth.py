"""
bench_synth.py - score leaf-segmentation methods on SYNTHETIC plants with exact ground truth.

  python pipeline/bench_synth.py --method C --n 20 [--set key=value ...] [--hard]

Prints leaf-count error, precision/recall @ IoU 0.5, mean matched IoU, number of merged
and split leaves.  SYNTHETIC: it ranks methods on a controlled problem, it does not
measure real-field accuracy.
"""
import argparse
import ast
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step5_leaf_instances as S5
import eval_leaves as EV
import synth_maize as SM

_CACHE = {}


def plants(n, hard, seed0=1000):
    key = (n, hard, seed0)
    if key not in _CACHE:
        out = []
        for i in range(n):
            kw = dict(noise=0.005, dense_whorl=1.6) if hard else {}
            out.append(SM.make_plant(seed0 + i, **kw))
        _CACHE[key] = out
    return _CACHE[key]


def bench(cfg, n=20, hard=False, seed0=1000, verbose=False, blade_only=False):
    """blade_only: score only blade points (sheath around the stalk excluded) - the part
    that matters for leaf length / area."""
    rows = []
    for pl in plants(n, hard, seed0):
        res = S5.segment_plant(pl["pts"], pl["stem"], cfg)
        lab = res["lab"]
        gt = SM.gt_index_lists(pl)
        if blade_only:
            lab = np.where(pl["kind"] == 2, lab, -1)
            gt = [g[pl["kind"][g] == 2] for g in gt]
        r = EV.gt_plant(lab, gt)
        rows.append(r)
        if verbose:
            print(f"   gt {r['gt_leaves']:2d} pred {r['pred_leaves']:2d} iou {r['mean_iou_matched']:.2f} "
                  f"P {r['precision']:.2f} R {r['recall']:.2f} merged {r['n_merged']} split {r['n_split']}")
    s = EV.gt_summary(rows)
    s["n_plants"] = len(rows)
    return s, rows


def parse_set(items, cfg):
    for kv in items:
        k, v = kv.split("=", 1)
        try:
            v = ast.literal_eval(v)
        except Exception:
            pass
        cfg[k] = v
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="A")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--hard", action="store_true")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("-v", action="store_true")
    ap.add_argument("--blade", action="store_true")
    a = ap.parse_args()
    cfg = parse_set(a.set, dict(S5.CONFIG, method=a.method))
    t = time.time()
    s, _ = bench(cfg, a.n, a.hard, verbose=a.v, blade_only=a.blade)
    print(f"[{a.method}{' hard' if a.hard else ''}] {s}   ({time.time()-t:.0f}s)")


if __name__ == "__main__":
    main()
