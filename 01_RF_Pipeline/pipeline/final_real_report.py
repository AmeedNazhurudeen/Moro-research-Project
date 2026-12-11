"""
final_real_report.py - every leaf method scored on the REAL hand-segmented leaves, all learned parts leave-one-scan-out.

  python pipeline/final_real_report.py [--no_leafml]

Writes results/reports/leaf_real_gt.json (per-scan rows, per-leaf IoUs) and leaf_real_gt_comparison.csv.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfpipe as R
import real_gt as G
import eval_real_gt as E
import exp_tipml as X
import leaf_learn as LL
import step5_leaf_instances as S5

TAUS = [0.04, 0.06, 0.08, 0.10, 0.13, 0.16, 0.20, 0.25]


def per_leaf(rows):
    return np.concatenate([np.array(r["ious"]) for r in rows.values()])


def row_of(name, rows):
    s = E.summary(rows)
    s["method"] = name
    s["per_scan_iou"] = {st: round(rows[st]["mean_iou"], 3) for st in rows}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_leafml", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    out, per = {}, {}

    def run(name, cfg, **kw):
        rows = E.evaluate(cfg, verbose=False, **kw)
        out[name] = row_of(name, rows); per[name] = rows
        print(f"{name:34s} mIoU {out[name]['mean_iou']:.3f}  found {out[name]['found']}/{out[name]['leaves']}  "
              f"merged {out[name]['merged']} split {out[name]['split']}   {out[name]['per_scan_iou']}", flush=True)

    base = dict(S5.CONFIG, method="D")
    for m in ("B", "A", "C"):
        run(f"{m}", dict(S5.CONFIG, method=m, min_leaf_pts=150))
    sweep = {}
    for tp in TAUS:
        sweep[tp] = E.evaluate(dict(base, tip_persist=tp), verbose=False)
    out["D_default"] = row_of("D (fixed 13 cm)", sweep[0.13]); per["D_default"] = sweep[0.13]
    # fixed threshold chosen honestly: leave-one-scan-out
    loso_rows = {}
    for hold in G.STAGES:
        best, bv = None, -1
        for tp in TAUS:
            ious = np.concatenate([np.array(sweep[tp][s]["ious"]) for s in G.STAGES if s != hold])
            if ious.mean() > bv:
                best, bv = tp, ious.mean()
        loso_rows[hold] = sweep[best][hold]
        print(f"   hold-out {hold}: other scans pick fixed persistence {best}")
    out["D_fixed_loso"] = row_of("D (fixed, chosen on other scans)", loso_rows); per["D_fixed_loso"] = loso_rows
    best_all = max(TAUS, key=lambda tp: per_leaf(sweep[tp]).mean())
    out["D_fixed_oracle"] = row_of(f"D (fixed {int(best_all*100)} cm, tuned on these labels)", sweep[best_all]); per["D_fixed_oracle"] = sweep[best_all]

    # Plan E, leave-one-scan-out
    cfgc = dict(S5.CONFIG, method="D", tip_cand_persist=S5.CONFIG["tip_cand_persist"])
    real = X.collect_real(cfgc)
    e_rows = {}
    for hold in G.STAGES:
        tr = [s for s in G.STAGES if s != hold]
        Xr = np.vstack([real[s][0][real[s][1] >= 0] for s in tr])
        yr = np.concatenate([real[s][1][real[s][1] >= 0] for s in tr])
        model = LL.fit_model(Xr, yr, None, "rf")
        cfg_h = dict(base, tip_selector=LL.make_selector(model, S5.CONFIG["tip_thr"]), tip_cand_persist=S5.CONFIG["tip_cand_persist"])
        e_rows.update(E.evaluate(cfg_h, stages=[hold], verbose=False))
    out["E_loso"] = row_of("E (learned tips, leave-one-scan-out)", e_rows); per["E_loso"] = e_rows
    print(f"{'E (learned tips, LOSO)':34s} mIoU {out['E_loso']['mean_iou']:.3f}  found {out['E_loso']['found']}/{out['E_loso']['leaves']}  "
          f"merged {out['E_loso']['merged']} split {out['E_loso']['split']}   {out['E_loso']['per_scan_iou']}", flush=True)

    if not a.no_leafml:
        import eval_leafml_loso as LM
        res = LM.main(thresholds=(0.85,))
        out["leaf_ml"] = row_of("earlier learned edges (leaf_ml)", res[0.85]); per["leaf_ml"] = res[0.85]

    # paired per-leaf comparison + bootstrap interval
    rng = np.random.default_rng(0)
    pair = {}
    for ref in ("D_default", "D_fixed_loso"):
        d = per_leaf(per["E_loso"]) - per_leaf(per[ref])
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        pair[f"E_minus_{ref}"] = dict(mean_diff=round(float(d.mean()), 3), ci95=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
                                      leaves_better=int((d > 0.05).sum()), leaves_worse=int((d < -0.05).sum()), leaves_same=int((np.abs(d) <= 0.05).sum()))
    print("paired:", json.dumps(pair))
    rep = dict(methods=out, paired=pair, sweep_per_scan={str(tp): {st: round(sweep[tp][st]["mean_iou"], 3) for st in G.STAGES} for tp in TAUS},
               sweep_all={str(tp): round(float(per_leaf(sweep[tp]).mean()), 3) for tp in TAUS},
               per_leaf={k: [round(float(x), 3) for x in per_leaf(v)] for k, v in per.items()},
               gt_note="hand labels cleaned: leaves with <300 or >6000 labelled points dropped (label artefacts)")
    (R.RESULTS / "reports" / "leaf_real_gt.json").write_text(json.dumps(rep, indent=1))
    with open(R.RESULTS / "reports" / "leaf_real_gt_comparison.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "leaves", "mean_iou", "found_at_0.5", "recall", "precision", "merged", "split", "P2", "P3", "P4", "P5"])
        for k, v in out.items():
            w.writerow([v["method"], v["leaves"], v["mean_iou"], v["found"], v["recall"], v["precision"], v["merged"], v["split"]] +
                       [v["per_scan_iou"][s] for s in G.STAGES])
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
