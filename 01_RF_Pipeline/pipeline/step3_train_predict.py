"""
====================================================================
 STEP 3 — Train the classifier and label every cloud (stem vs leaf)
====================================================================

 IN   data/3_ground_removed/G-*.ply      plant points only
      data/4_labels/P*-stem.ply, P*-leaf.ply
 OUT  results/model/et_model.joblib
      results/predictions/G-*__pred.ply   brown stem, green leaf, black unsure
      results/reports/, results/figures/

 THE CONFIGURATION BELOW WAS NOT GUESSED
   About 30 configurations were compared; the log is in
   results/reports/tuning_log.csv and smoothing_log.csv. Each choice
   was made on LEAVE-ONE-STAGE-OUT score, never on the random split.
   That distinction mattered: neighbourhood scale k=200 pushed the
   random split UP to 0.813 stem IoU while pushing generalisation
   DOWN to 0.571 -- it was memorising, not learning.

     ExtraTrees over RandomForest            stem 0.552 vs 0.536
     scales (20, 50, 100)                    stem 0.583
     + min_samples_leaf=4, depth 20, log2    stem 0.598
     + soft smoothing k=96                   stem 0.626

 WHY EXTRATREES
   Both build many trees and vote. A Random Forest searches for the
   best threshold at each split; ExtraTrees picks thresholds at
   random and keeps the best of those. The extra randomness is a
   regulariser -- it fits the training data slightly worse and unseen
   growth stages slightly better, which is what we want. It is also
   about 5x faster to train.

 WHY SMOOTHING IS NOT OPTIONAL
   The forest judges each point alone, blind to its neighbours, so its
   raw output contains physically impossible points such as a single
   stem point inside a leaf blade. Averaging class probabilities over
   each point's 96 nearest neighbours removes that speckle while
   leaving genuine boundaries intact.

 RUN   python pipeline/step3_train_predict.py
====================================================================
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfpipe as R


# ═════════════════════════════════════════════════════════════════
#  TUNED CONFIGURATION
# ═════════════════════════════════════════════════════════════════
CONFIG = {
    "ks":               R.SCALES,      # (20, 50, 100) neighbourhood sizes
    "model":            "rf",          # "rf" | "et"   (Task B: RF won once column features existed)
    "column_feats":     True,          # +4 label-free column features (stem-axis distance, ...)
    "n_estimators":     500,
    "max_depth":        20,
    "min_samples_leaf": 4,
    "max_features":     "log2",
    "class_weight":     {0: 3.0, 1: 1.0},   # stem is outnumbered ~1:5.7
    "random_state":     42,

    "smooth_k":         96,
    "smooth_rounds":    2,
    "stem_cleanup_min": 150,           # drop isolated stem blobs smaller than this
    "conf_threshold":   0.55,

    "junction_labels":  True,           # final model also learns from my 13 junction plants (data/4_labels_extra_ALL)
    "test_size":        0.30,
    "loso_stages":      ["P2", "P3", "P5"],   # P1 has no stem labels
}
# ═════════════════════════════════════════════════════════════════


def make_clf(n=None):
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    cls = RandomForestClassifier if CONFIG["model"] == "rf" else ExtraTreesClassifier
    return cls(
        n_estimators=n or CONFIG["n_estimators"],
        max_depth=CONFIG["max_depth"],
        min_samples_leaf=CONFIG["min_samples_leaf"],
        max_features=CONFIG["max_features"],
        class_weight=CONFIG["class_weight"],
        random_state=CONFIG["random_state"], n_jobs=-1)


def labelled_rows(pts, stage):
    idx, ys = [], []
    for cls, nm in [(R.CLASS_STEM, "stem"), (R.CLASS_LEAF, "leaf")]:
        lp = R.LABEL_DIR / f"{stage}-{nm}.ply"
        if not lp.exists():
            continue
        i, _, _ = R.match_indices(pts, R.load_ply_xyz(lp))
        idx.append(i); ys.append(np.full(len(i), cls, dtype=int))
    return np.concatenate(idx), np.concatenate(ys)


def main():
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (accuracy_score, confusion_matrix,
                                 classification_report, cohen_kappa_score)
    from scipy.spatial import cKDTree
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import joblib

    t0 = time.time()
    ks = CONFIG["ks"]
    names = R.feature_names(ks, CONFIG["column_feats"])
    for d in ("model", "reports", "figures", "predictions"):
        (R.RESULTS / d).mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(" STEP 3 — TRAIN + PREDICT   (stem vs leaf)")
    print("=" * 70)

    print("\n[1/5] Loading labels")
    X, y, stage = R.build_training_set(ks, extra=CONFIG["column_feats"])
    ids = sorted(np.unique(y))
    print(f"  {len(y):,} labelled points, {X.shape[1]} features {ks}")
    for c in ids:
        print(f"    {R.CLASS_NAMES[c]:<6}{int((y == c).sum()):>8,}")

    print("\n[2/5] Random 30% hold-out  (optimistic reference)")
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=CONFIG["test_size"], random_state=42, stratify=y)
    c0 = make_clf(); c0.fit(Xtr, ytr)
    p0 = c0.predict(Xte)
    acc = accuracy_score(yte, p0)
    kappa = cohen_kappa_score(yte, p0)
    cm = confusion_matrix(yte, p0, labels=ids)
    report = classification_report(yte, p0, labels=ids,
                                   target_names=[R.CLASS_NAMES[c] for c in ids],
                                   digits=4)
    iou, miou = R.iou_scores(cm, ids)
    print(f"  accuracy {acc:.4f}  kappa {kappa:.4f}  stem {iou['stem']:.4f}  "
          f"leaf {iou['leaf']:.4f}  mIoU {miou:.4f}")

    print("\n[3/5] Leave-one-stage-out with smoothing  (the honest number)")
    per_stage, sm_stem, sm_acc, sm_miou = [], [], [], []
    for st in CONFIG["loso_stages"]:
        m = stage == st
        c = make_clf(n=200); c.fit(X[~m], y[~m])
        cloud = R.GDIR / R.STAGES[st]
        pts = R.cached_points(cloud)
        P = c.predict_proba(R.cached_features(cloud, ks, extra=CONFIG["column_feats"]))
        Ps = R.smooth_proba(pts, P, k=CONFIG["smooth_k"], rounds=CONFIG["smooth_rounds"])
        li, yt = labelled_rows(pts, st)
        raw = np.array([ids[i] for i in P.argmax(axis=1)])[li]
        sm_all = R.cleanup_stems(pts, np.array([ids[i] for i in Ps.argmax(axis=1)]),
                                 CONFIG["stem_cleanup_min"])
        sm = sm_all[li]
        ir, _ = R.iou_scores(confusion_matrix(yt, raw, labels=ids), ids)
        isv, ms = R.iou_scores(confusion_matrix(yt, sm, labels=ids), ids)
        a = accuracy_score(yt, sm)
        print(f"  hold out {st}:  stem {ir['stem']:.4f} -> {isv['stem']:.4f}"
              f"   leaf {isv['leaf']:.4f}   acc {a:.4f}")
        per_stage.append({"held_out_stage": st,
                          "stem_iou_raw": round(ir["stem"], 4),
                          "stem_iou_smoothed": round(isv["stem"], 4),
                          "leaf_iou_smoothed": round(isv["leaf"], 4),
                          "accuracy": round(a, 4), "mIoU": round(ms, 4)})
        sm_stem.append(isv["stem"]); sm_acc.append(a); sm_miou.append(ms)
    loso_stem, loso_acc, loso_miou = (float(np.mean(sm_stem)),
                                      float(np.mean(sm_acc)),
                                      float(np.mean(sm_miou)))
    print(f"  MEAN  accuracy {loso_acc:.4f}   stem IoU {loso_stem:.4f}   mIoU {loso_miou:.4f}")

    print("\n[4/5] Final model on all labelled data")
    if CONFIG.get("junction_labels"):
        Xf, yf, _ = R.build_training_set(ks, extra=CONFIG["column_feats"], use_extra_labels=True,
                                         extra_dir=R.ROOT / "data" / "4_labels_extra_ALL")
        print(f"  + junction labels: {len(yf):,} points ({len(yf)-len(y):,} added)")
    else:
        Xf, yf = X, y
    final = make_clf(); final.fit(Xf, yf)
    imp = final.feature_importances_
    order = np.argsort(imp)[::-1]
    joblib.dump({"model": final, "config": CONFIG, "feature_names": names,
                 "class_ids": ids, "ks": ks,
                 "extra": CONFIG["column_feats"]}, R.MODEL_FILE, compress=3)
    print(f"  -> {R.MODEL_FILE.relative_to(R.ROOT)}")

    lines = ["STEM vs LEAF — TRAINING REPORT", "=" * 70, "",
             "INPUT", "-" * 70,
             "  clouds : data/3_ground_removed  (CSF + DTM + kNN + HAG)",
             "  labels : data/4_labels          (drawn on those same clouds)",
             f"  features: {len(names)} = 14 shape features x scales {ks}", "",
             "TRAINING DATA", "-" * 70]
    for st in R.STAGES:
        m = stage == st
        if m.any():
            per = "  ".join(f"{R.CLASS_NAMES[c]}={int(((y == c) & m).sum()):,}" for c in ids)
            lines.append(f"  {st}  {int(m.sum()):>7,} pts   {per}")
    lines.append(f"  TOTAL {len(y):>25,}")
    lines += ["", "HYPERPARAMETERS", "-" * 70]
    for k_ in ("n_estimators", "max_depth", "min_samples_leaf", "max_features",
               "class_weight", "smooth_k", "smooth_rounds", "conf_threshold"):
        lines.append(f"  {k_:<20}{CONFIG[k_]}")
    lines += ["", "RESULT 1 — random 30% hold-out (optimistic)", "-" * 70,
              f"  accuracy {acc:.4f}   kappa {kappa:.4f}",
              f"  IoU stem {iou['stem']:.4f}   IoU leaf {iou['leaf']:.4f}   mIoU {miou:.4f}",
              "", f"  confusion matrix (rows=truth, cols=pred, "
                  f"{[R.CLASS_NAMES[c] for c in ids]}):", f"{cm}", "", report,
              "", "RESULT 2 — leave-one-stage-out, smoothed (honest)", "-" * 70]
    for r in per_stage:
        lines.append(f"  hold out {r['held_out_stage']}   stem {r['stem_iou_raw']:.4f} -> "
                     f"{r['stem_iou_smoothed']:.4f}   leaf {r['leaf_iou_smoothed']:.4f}   "
                     f"acc {r['accuracy']:.4f}")
    lines += [f"  MEAN accuracy {loso_acc:.4f}   stem IoU {loso_stem:.4f}   mIoU {loso_miou:.4f}",
              "", "TOP 20 FEATURES", "-" * 70]
    for i in order[:20]:
        lines.append(f"  {names[i]:<22}{imp[i]:.4f}")
    (R.RESULTS / "reports" / "train_report.txt").write_text("\n".join(lines) + "\n")

    row = {"algorithm": {"rf": "RandomForest", "et": "ExtraTrees"}[CONFIG["model"]], "scales": str(ks), "n_features": X.shape[1],
           "n_estimators": CONFIG["n_estimators"], "max_depth": CONFIG["max_depth"],
           "min_samples_leaf": CONFIG["min_samples_leaf"],
           "max_features": CONFIG["max_features"],
           "smoothing": f"soft_k{CONFIG['smooth_k']}",
           "split_acc": round(acc, 4), "split_stem_iou": round(iou["stem"], 4),
           "split_leaf_iou": round(iou["leaf"], 4), "split_miou": round(miou, 4),
           "loso_acc": round(loso_acc, 4), "loso_stem_iou": round(loso_stem, 4),
           "loso_miou": round(loso_miou, 4)}
    with open(R.RESULTS / "reports" / "metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row)); w.writeheader(); w.writerow(row)
    with open(R.RESULTS / "reports" / "per_stage_scores.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_stage[0])); w.writeheader()
        w.writerows(per_stage)

    labs = [R.CLASS_NAMES[c] for c in ids]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.3))
    ax[0].imshow(cm, cmap="Greens")
    ax[0].set_xticks(range(len(labs)), labs); ax[0].set_yticks(range(len(labs)), labs)
    ax[0].set_xlabel("predicted"); ax[0].set_ylabel("truth")
    ax[0].set_title("Confusion matrix (held-out)")
    for i in range(len(labs)):
        for j in range(len(labs)):
            ax[0].text(j, i, f"{cm[i,j]:,}", ha="center", va="center", fontsize=11,
                       color="white" if cm[i, j] > cm.max()/2 else "black")
    ax[1].bar(labs + ["mIoU"], [iou[l] for l in labs] + [miou],
              color=["#964B28", "#3C9628", "#444441"])
    ax[1].set_ylim(0, 1.05); ax[1].set_title("IoU  (1.0 = perfect)")
    for i, v in enumerate([iou[l] for l in labs] + [miou]):
        ax[1].text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(R.RESULTS / "figures" / "confusion_matrix_iou.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    top = order[:20]
    ax.barh([names[i] for i in top][::-1], imp[top][::-1], color="#2C5F2D")
    ax.set_xlabel("importance"); ax.set_title("Top 20 features")
    fig.tight_layout()
    fig.savefig(R.RESULTS / "figures" / "feature_importance.png", dpi=140)
    plt.close(fig)

    print("\n[5/5] Predicting every cloud")
    bundle = {"model": final, "config": CONFIG, "class_ids": ids, "ks": ks,
              "extra": CONFIG["column_feats"]}
    cmap = {0: "#964B28", 1: "#3C9628", -1: "#000000"}
    rows = []
    for st, fname in R.STAGES.items():
        f = R.GDIR / fname
        if not f.exists():
            continue
        out = R.RESULTS / "predictions" / f"{f.stem}__pred.ply"
        pts, lab = R.predict_cloud(f, bundle)
        n = len(pts)
        cnt = {R.CLASS_NAMES.get(c, "unknown"): int((lab == c).sum())
               for c in list(ids) + [R.CLASS_UNKNOWN]}
        print(f"  [{fname}] " + "  ".join(f"{k_} {v_:,} ({100*v_/n:.1f}%)"
                                          for k_, v_ in cnt.items()))
        R.write_ply(out, pts, R.labels_to_rgb(lab))     # always rewrite: the model changed
        png = R.RESULTS / "figures" / f"{f.stem}__overview.png"
        if True:
            f2, a2 = plt.subplots(figsize=(16, 4.5))
            for c in [-1, 0, 1]:
                mm = lab == c
                if mm.any():
                    a2.scatter(pts[mm, 1], pts[mm, 2], s=0.3, c=cmap[c], linewidths=0,
                               label=f"{R.CLASS_NAMES.get(c,'unknown')} ({int(mm.sum()):,})")
            a2.set_title(f"{f.stem} — stem vs leaf")
            a2.set_xlabel("Y [m]"); a2.set_ylabel("Z [m]"); a2.set_aspect("equal")
            a2.legend(markerscale=16, fontsize=9, loc="upper left")
            f2.tight_layout(); f2.savefig(png, dpi=140); plt.close(f2)
        rows.append({"file": fname, "points": n, **cnt,
                     "stem_pct": round(100*cnt.get("stem", 0)/n, 1),
                     "leaf_pct": round(100*cnt.get("leaf", 0)/n, 1),
                     "unknown_pct": round(100*cnt.get("unknown", 0)/n, 1)})

    keys = ["file", "points", "stem", "leaf", "unknown",
            "stem_pct", "leaf_pct", "unknown_pct"]
    with open(R.RESULTS / "predictions" / "prediction_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, 0) for k in keys})

    print(f"\nDONE in {time.time()-t0:.1f}s")
    print(f"  random hold-out : accuracy {acc:.4f}  stem IoU {iou['stem']:.4f}  mIoU {miou:.4f}")
    print(f"  leave-one-stage : accuracy {loso_acc:.4f}  stem IoU {loso_stem:.4f}  mIoU {loso_miou:.4f}")


if __name__ == "__main__":
    main()
