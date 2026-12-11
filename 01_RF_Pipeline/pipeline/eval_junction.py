"""
Evaluate the effect of the extra junction labels.

 TEST A  held-out junction sites (data/4_labels_extra_TEST, never trained on):
         stem IoU, leaf IoU, accuracy, share of 'unsure' on those points.
 TEST B  unsure (black) points over whole scans.
 TEST C  leave-one-stage-out on the ORIGINAL hand labels (the honest number
         used on the slides), with vs without the extra labels.

Models compared
   BASE    results/model/et_model.joblib (or --base)   trained on original labels only
   JUNC    results/model/junction_eval_model.joblib    original + TRAIN junction sites
Usage:  python pipeline/eval_junction.py [A|B|C]
"""
import sys, json, time
from pathlib import Path
import numpy as np, joblib
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfpipe as R
import step3_train_predict as S
from scipy.spatial import cKDTree
from sklearn.metrics import confusion_matrix

BASE = Path(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != '-' else R.RESULTS / "_backup_before_junction_labels" / "et_model.joblib"
JUNC = R.RESULTS / "model" / "junction_eval_model.joblib"
CACHE = R.RESULTS / "_eval_cache"; CACHE.mkdir(exist_ok=True)
TEST = R.ROOT / "data" / "4_labels_extra_TEST"
OUT = R.RESULTS / "reports"


def infer(tag, bundle, st):
    f = R.GDIR / R.STAGES[st]
    c = CACHE / f"{tag}_{st}.npz"
    if c.exists():
        d = np.load(c); return d["lab"], d["pstem"]
    pts = R.cached_points(f)
    C = bundle["config"]
    clf = bundle["model"]
    X = R.cached_features(f, bundle["ks"], extra=bundle["extra"])
    P = R.smooth_proba(pts, clf.predict_proba(X), k=C["smooth_k"], rounds=C["smooth_rounds"])
    lab = np.array([bundle["class_ids"][i] for i in P.argmax(axis=1)])
    lab = R.cleanup_stems(pts, lab, C.get("stem_cleanup_min", 0))
    lab = np.where(P.max(axis=1) >= C["conf_threshold"], lab, R.CLASS_UNKNOWN)
    np.savez_compressed(c, lab=lab, pstem=P[:, 0])
    return lab, P[:, 0]


def test_rows(st):
    pts = R.cached_points(R.GDIR / R.STAGES[st])
    idx, ys = [], []
    for cls, nm in ((0, "stem"), (1, "leaf")):
        p = TEST / f"{st}-{nm}.ply"
        if p.exists():
            i, _, _ = R.match_indices(pts, R.load_ply_xyz(p)); idx.append(i); ys.append(np.full(len(i), cls))
    return np.concatenate(idx), np.concatenate(ys)


def score(y, lab):
    """IoU with 'unsure' counted as wrong; also share of unsure"""
    ids = [0, 1]
    unsure = float((lab == R.CLASS_UNKNOWN).mean())
    cm = confusion_matrix(y, np.where(lab == R.CLASS_UNKNOWN, 1 - y, lab), labels=ids)  # unsure -> counted wrong
    iou, miou = R.iou_scores(cm, ids)
    acc = float(((lab == y)).mean())
    return dict(stem_iou=iou["stem"], leaf_iou=iou["leaf"], mIoU=miou, acc=acc, unsure=unsure, n=len(y))


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "A"
    base = joblib.load(BASE); junc = joblib.load(JUNC)
    lines = []
    if what == "A":
        rows = {}
        for st in ("P2", "P3", "P5"):
            idx, y = test_rows(st)
            for tag, b in (("base", base), ("junc", junc)):
                t = time.time(); lab, _ = infer(tag, b, st)
                rows[(tag, st)] = score(y, lab[idx]); print(tag, st, {k: round(v, 4) if isinstance(v, float) else v for k, v in rows[(tag, st)].items()}, f"{time.time()-t:.0f}s", flush=True)
        # pooled
        for tag in ("base", "junc"):
            ys, ls = [], []
            for st in ("P2", "P3", "P5"):
                idx, y = test_rows(st); lab, _ = infer(tag, base if tag == "base" else junc, st); ys.append(y); ls.append(lab[idx])
            rows[(tag, "ALL")] = score(np.concatenate(ys), np.concatenate(ls)); print(tag, "ALL", rows[(tag, "ALL")], flush=True)
        json.dump({f"{k[0]}|{k[1]}": v for k, v in rows.items()}, open(OUT / "junction_testA.json", "w"), indent=1)
    if what == "B":
        out = {}
        for st in ("P2", "P3", "P4", "P5"):
            pts = R.cached_points(R.GDIR / R.STAGES[st])
            for tag, b in (("base", base), ("junc", junc)):
                lab, _ = infer(tag, b, st)
                un = lab == R.CLASS_UNKNOWN
                out[f"{tag}|{st}"] = dict(points=len(lab), stem=int((lab == 0).sum()), unsure=int(un.sum()), unsure_pct=round(100 * un.mean(), 2))
                print(tag, st, out[f"{tag}|{st}"], flush=True)
        json.dump(out, open(OUT / "junction_testB.json", "w"), indent=1)
    if what == "C":
        fn = OUT / "junction_testC.json"
        out = json.load(open(fn)) if fn.exists() else {}
        only = sys.argv[3] if len(sys.argv) > 3 else None
        for tag, use in (("base", False), ("junc", True)):
            if only and tag != only:
                continue
            X, y, stage = R.build_training_set(R.SCALES, extra=True, use_extra_labels=use)
            # original-label evaluation rows
            per = []
            for st in S.CONFIG["loso_stages"]:
                m = stage == st
                c = S.make_clf(n=200); c.fit(X[~m], y[~m])
                cloud = R.GDIR / R.STAGES[st]; pts = R.cached_points(cloud)
                P = c.predict_proba(R.cached_features(cloud, R.SCALES, extra=True))
                Ps = R.smooth_proba(pts, P, k=S.CONFIG["smooth_k"], rounds=S.CONFIG["smooth_rounds"])
                li, yt = S.labelled_rows(pts, st)
                sm = R.cleanup_stems(pts, np.array([[0, 1][i] for i in Ps.argmax(axis=1)]), S.CONFIG["stem_cleanup_min"])[li]
                isv, ms = R.iou_scores(confusion_matrix(yt, sm, labels=[0, 1]), [0, 1])
                per.append(dict(stage=st, stem_iou=isv["stem"], leaf_iou=isv["leaf"], mIoU=ms, acc=float((sm == yt).mean())))
                print(tag, st, {k: round(v, 4) if isinstance(v, float) else v for k, v in per[-1].items()}, flush=True)
            out[tag] = dict(per_stage=per, mean_stem_iou=float(np.mean([p["stem_iou"] for p in per])),
                            mean_mIoU=float(np.mean([p["mIoU"] for p in per])), mean_acc=float(np.mean([p["acc"] for p in per])))
            print(tag, "MEAN", {k: round(v, 4) for k, v in out[tag].items() if k != "per_stage"}, flush=True)
            json.dump(out, open(fn, "w"), indent=1)


if __name__ == "__main__":
    main()
