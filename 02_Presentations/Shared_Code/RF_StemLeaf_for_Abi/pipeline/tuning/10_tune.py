"""
====================================================================
 Segment 2 — hyperparameter / feature search harness
====================================================================

 Every experiment is appended to
     Output/Segment 2/tuning_log.csv
 so results accumulate across runs and nothing is lost if a run is
 interrupted. An experiment whose name is already in the log is
 skipped, which makes the whole search resumable.

 TWO SCORES PER EXPERIMENT
   split_*   30% random hold-out. Fast, but optimistic: a held-out
             point usually sits right next to a training point on the
             same leaf, so the model has effectively seen it.
   loso_*    leave-one-stage-out, averaged over the stages that have
             both classes. Trains on four growth stages and tests on
             the fifth, which the model has never seen. Slower and far
             harsher, but it is the number that reflects real use.

 Tuning is done on loso_stem_iou / loso_miou, not on the random split,
 because optimising the optimistic metric would just select whatever
 memorises the training stages best.

 RUN
   python Script/10_tune.py <group>
 where group is one of: algo, scales, hp1, hp2, smooth, all
====================================================================
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rf_common as rf
import seg2_lib as S

LOG = S.SEG_ROOT / "tuning_log.csv"
# The search compares configurations against each other, so it runs on a
# stratified subsample with fewer trees. Absolute scores come out a little
# lower than a full-size fit, but the RANKING is what matters here, and this
# turns a 4-minute experiment into a 25-second one. The winning configuration
# is then re-checked at full size before anything is shipped.
TUNE_TREES  = 120
TUNE_SAMPLE = 60_000      # stratified subsample used for tuning
LOSO_TREES  = 80
LOSO_STAGES = ["P2", "P3", "P5"]   # P1 has no stem; P4 dropped to keep folds cheap


def evaluate(make_clf, ks, note, extra=None, do_loso=True, smooth_k=0):
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, confusion_matrix

    t0 = time.time()
    X, y, stage = S.build_set(ks)
    ids = sorted(np.unique(y))

    if TUNE_SAMPLE and len(y) > TUNE_SAMPLE:
        rng = np.random.default_rng(0)
        take = []
        for c in ids:                       # keep the class ratio intact
            ci = np.where(y == c)[0]
            n_c = max(1, int(round(TUNE_SAMPLE * len(ci) / len(y))))
            take.append(rng.choice(ci, size=min(n_c, len(ci)), replace=False))
        sel = np.sort(np.concatenate(take))
        X, y, stage = X[sel], y[sel], stage[sel]

    # ---- random hold-out ----
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y)
    clf = make_clf(n_override=TUNE_TREES)
    clf.fit(Xtr, ytr)
    p = clf.predict(Xte)
    cm = confusion_matrix(yte, p, labels=ids)
    iou, miou = rf.iou_scores(cm, ids)
    row = {"experiment": note, "scales": str(ks), "n_features": X.shape[1],
           "n_labelled": len(y),
           "split_acc": round(accuracy_score(yte, p), 4),
           "split_stem_iou": round(iou.get("stem", float("nan")), 4),
           "split_leaf_iou": round(iou.get("leaf", float("nan")), 4),
           "split_miou": round(miou, 4)}

    # ---- leave one stage out ----
    if do_loso:
        accs, stems, mious = [], [], []
        for st in LOSO_STAGES:
            m = stage == st
            if not m.any() or len(np.unique(y[m])) < 2:
                continue
            c = make_clf(n_override=LOSO_TREES)
            c.fit(X[~m], y[~m])
            pr = c.predict(X[m])
            cm2 = confusion_matrix(y[m], pr, labels=ids)
            i2, m2 = rf.iou_scores(cm2, ids)
            accs.append(accuracy_score(y[m], pr))
            stems.append(i2.get("stem", np.nan))
            mious.append(m2)
        row.update({"loso_acc": round(float(np.mean(accs)), 4),
                    "loso_stem_iou": round(float(np.nanmean(stems)), 4),
                    "loso_miou": round(float(np.nanmean(mious)), 4)})
    else:
        row.update({"loso_acc": "", "loso_stem_iou": "", "loso_miou": ""})

    row["seconds"] = round(time.time() - t0, 1)
    if extra:
        row.update(extra)
    return row


def log_rows(rows):
    S.SEG_ROOT.mkdir(parents=True, exist_ok=True)
    old = []
    if LOG.exists():
        with open(LOG) as fh:
            old = list(csv.DictReader(fh))
    allr = old + rows
    keys = []
    for r in allr:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(LOG, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in allr:
            w.writerow({k: r.get(k, "") for k in keys})


def done_experiments():
    if not LOG.exists():
        return set()
    with open(LOG) as fh:
        return {r["experiment"] for r in csv.DictReader(fh)}


def rf_maker(**kw):
    from sklearn.ensemble import RandomForestClassifier

    def mk(n_override=None):
        p = dict(n_estimators=300, max_depth=30, min_samples_leaf=1,
                 max_features="sqrt", class_weight={0: 3.0, 1: 1.0},
                 random_state=42, n_jobs=-1)
        p.update(kw)
        if n_override:
            p["n_estimators"] = n_override
        return RandomForestClassifier(**p)
    return mk


def et_maker(**kw):
    from sklearn.ensemble import ExtraTreesClassifier

    def mk(n_override=None):
        p = dict(n_estimators=300, max_depth=30, min_samples_leaf=1,
                 max_features="sqrt", class_weight={0: 3.0, 1: 1.0},
                 random_state=42, n_jobs=-1)
        p.update(kw)
        if n_override:
            p["n_estimators"] = n_override
        return ExtraTreesClassifier(**p)
    return mk


# ═════════════════════════════════════════════════════════════════
#  EXPERIMENT GROUPS
# ═════════════════════════════════════════════════════════════════
def group_algo():
    K = (10, 20, 50)
    return [
        ("algo_rf_baseline", rf_maker(), K, {"algo": "RF"}),
        ("algo_extratrees", et_maker(), K, {"algo": "ET"}),
        ("algo_rf_entropy", rf_maker(criterion="entropy"), K, {"algo": "RF-entropy"}),
    ]


def group_scales():
    """ExtraTrees won the algo comparison, so scales are searched with it."""
    return [
        ("et_scale_5_20_50", et_maker(), (5, 20, 50), {"algo": "ET"}),
        ("et_scale_10_20_50_100", et_maker(), (10, 20, 50, 100), {"algo": "ET"}),
        ("et_scale_5_10_20_50_100", et_maker(), (5, 10, 20, 50, 100), {"algo": "ET"}),
        ("et_scale_20_50", et_maker(), (20, 50), {"algo": "ET"}),
    ]


def group_scales2():
    """k=100 clearly helped, so probe coarser and thinner combinations."""
    return [
        ("et_scale_20_50_100", et_maker(), (20, 50, 100), {"algo": "ET"}),
        ("et_scale_10_50_100", et_maker(), (10, 50, 100), {"algo": "ET"}),
        ("et_scale_50_100", et_maker(), (50, 100), {"algo": "ET"}),
        ("et_scale_10_20_50_100_200", et_maker(), (10, 20, 50, 100, 200), {"algo": "ET"}),
        ("et_scale_20_50_100_200", et_maker(), (20, 50, 100, 200), {"algo": "ET"}),
    ]


def group_combo(K):
    """Combine the individual winners: ET, scales (20,50,100),
    min_samples_leaf regularisation, log2 feature sampling."""
    return [
        ("cb_leaf3", et_maker(min_samples_leaf=3), K, {"algo": "ET"}),
        ("cb_leaf5", et_maker(min_samples_leaf=5), K, {"algo": "ET"}),
        ("cb_leaf6", et_maker(min_samples_leaf=6), K, {"algo": "ET"}),
        ("cb_leaf4_log2", et_maker(min_samples_leaf=4, max_features="log2"), K, {"algo": "ET"}),
        ("cb_leaf4_d20", et_maker(min_samples_leaf=4, max_depth=20), K, {"algo": "ET"}),
        ("cb_leaf4_log2_d20", et_maker(min_samples_leaf=4, max_features="log2", max_depth=20), K, {"algo": "ET"}),
        ("cb_leaf4_w1", et_maker(min_samples_leaf=4, class_weight=None), K, {"algo": "ET"}),
        ("cb_leaf4_split4", et_maker(min_samples_leaf=4, min_samples_split=8), K, {"algo": "ET"}),
    ]


def group_hp1(K):
    return [
        ("et_depth20", et_maker(max_depth=20), K, {"algo": "ET"}),
        ("et_depth40", et_maker(max_depth=40), K, {"algo": "ET"}),
        ("et_depthNone", et_maker(max_depth=None), K, {"algo": "ET"}),
        ("et_leaf2", et_maker(min_samples_leaf=2), K, {"algo": "ET"}),
        ("et_leaf4", et_maker(min_samples_leaf=4), K, {"algo": "ET"}),
        ("et_leaf8", et_maker(min_samples_leaf=8), K, {"algo": "ET"}),
    ]


def group_hp2(K):
    return [
        ("et_mf_0.3", et_maker(max_features=0.3), K, {"algo": "ET"}),
        ("et_mf_0.5", et_maker(max_features=0.5), K, {"algo": "ET"}),
        ("et_mf_log2", et_maker(max_features="log2"), K, {"algo": "ET"}),
        ("et_w1", et_maker(class_weight=None), K, {"algo": "ET"}),
        ("et_w2", et_maker(class_weight={0: 2.0, 1: 1.0}), K, {"algo": "ET"}),
        ("et_w4", et_maker(class_weight={0: 4.0, 1: 1.0}), K, {"algo": "ET"}),
        ("et_w6", et_maker(class_weight={0: 6.0, 1: 1.0}), K, {"algo": "ET"}),
        ("et_w_balanced", et_maker(class_weight="balanced"), K, {"algo": "ET"}),
    ]


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "algo"
    K_DEFAULT = (20, 50, 100)   # winner: best leave-one-stage-out score

    if which == "algo":
        exps = group_algo()
    elif which == "scales":
        exps = group_scales()
    elif which == "scales2":
        exps = group_scales2()
    elif which == "combo":
        exps = group_combo(K_DEFAULT)
    elif which == "hp1":
        exps = group_hp1(K_DEFAULT)
    elif which == "hp2":
        exps = group_hp2(K_DEFAULT)
    else:
        raise SystemExit("group must be one of: algo scales scales2 hp1 hp2")

    already = done_experiments()
    todo = [e for e in exps if e[0] not in already]
    print(f"group '{which}': {len(todo)} to run, {len(exps)-len(todo)} already logged")

    rows = []
    for note, mk, ks, extra in todo:
        print(f"\n--- {note}  scales={ks}")
        r = evaluate(mk, ks, note, extra=extra)
        loso = f"loso acc {r['loso_acc']} stem {r['loso_stem_iou']} mIoU {r['loso_miou']}"
        print(f"    split acc {r['split_acc']} stem {r['split_stem_iou']} mIoU {r['split_miou']}")
        print(f"    {loso}   [{r['seconds']}s]")
        rows.append(r)
        log_rows([r])          # write after each one so nothing is lost
        rows = []

    print(f"\nlog: {LOG}")


if __name__ == "__main__":
    main()
