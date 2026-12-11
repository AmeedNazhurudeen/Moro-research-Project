"""
train_tip_verifier.py - train the final Plan-E tip verifier on ALL four hand-labelled scans and save it.

  python pipeline/train_tip_verifier.py

Writes results/model/leaf_tip_verifier.joblib and results/reports/tip_verifier_report.json
(training counts, feature importance). The honest accuracy of the method is the leave-one-scan-out score from
exp_tipml.py / final_real_report.py, NOT a score of this final model on the scans it was trained on.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfpipe as R
import real_gt as G
import exp_tipml as X
import leaf_learn as LL
import step5_leaf_instances as S5


def main():
    import joblib
    cfg = dict(S5.CONFIG, method="D", tip_cand_persist=S5.CONFIG["tip_cand_persist"])
    real = X.collect_real(cfg)
    Xs = np.vstack([real[s][0][real[s][1] >= 0] for s in G.STAGES])
    ys = np.concatenate([real[s][1][real[s][1] >= 0] for s in G.STAGES])
    model = LL.fit_model(Xs, ys, None, "rf", seed=0)
    out = R.RESULTS / "model" / "leaf_tip_verifier.joblib"
    joblib.dump(model, out, compress=3)
    imp = dict(zip(LL.FEATURES, [round(float(v), 4) for v in model.feature_importances_]))
    rep = dict(train_candidates=int(len(ys)), real_tips=int((ys == 1).sum()), spurious=int((ys == 0).sum()),
               per_scan={s: dict(candidates=int((real[s][1] >= 0).sum()), tips=int((real[s][1] == 1).sum())) for s in G.STAGES},
               feature_importance=dict(sorted(imp.items(), key=lambda kv: -kv[1])))
    (R.RESULTS / "reports" / "tip_verifier_report.json").write_text(json.dumps(rep, indent=1))
    print("saved", out)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
