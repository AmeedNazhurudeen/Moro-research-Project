"""
compare_methods.py - the final head-to-head of the leaf-segmentation methods.

  A  stem-anchored geodesic growth      (first plan)
  B  stem removed + connected components (baseline)
  C  A + crease-aware growth             (intermediate)
  D  tip-persistence midrib tracing + orientation-gated random walker  (new)

SYNTHETIC (exact ground truth): 3 independent sets of 16 plants, easy + hard variants.
REAL (no ground truth): unsupervised sanity checks only (see real_checks.py).

writes results/reports/leaf_method_comparison.csv and prints a markdown table.
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfpipe as R
import step5_leaf_instances as S5
import bench_synth as B
import real_checks as RC

METHODS = {
    "A": dict(method="A", min_leaf_pts=150),
    "B": dict(method="B", min_leaf_pts=150),
    "C": dict(method="C", min_leaf_pts=150),
    "D": dict(method="D"),
}


def main():
    rows = []
    for name, ov in METHODS.items():
        cfg = dict(S5.CONFIG, **ov)
        row = {"method": name}
        for hard in (False, True):
            tag = "hard" if hard else "easy"
            for blade in (True,):
                ss = [B.bench(cfg, 16, hard, seed0=s, blade_only=blade)[0] for s in (1000, 5000, 9000)]
                row[f"syn_{tag}_iou"] = round(float(np.mean([s["mean_matched_iou"] for s in ss])), 3)
                row[f"syn_{tag}_P@0.5"] = round(float(np.mean([s["precision@0.5"] for s in ss])), 3)
                row[f"syn_{tag}_R@0.5"] = round(float(np.mean([s["recall@0.5"] for s in ss])), 3)
                row[f"syn_{tag}_count_mae"] = round(float(np.mean([s["count_mae"] for s in ss])), 2)
                row[f"syn_{tag}_merged"] = int(sum(s["n_merged"] for s in ss))
        rr, _ = RC.real_report(cfg, stability=True)
        row.update({f"real_{k}": v for k, v in rr.items()})
        rows.append(row)
        print(name, row, flush=True)
    out = R.RESULTS / "reports" / "leaf_method_comparison.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
