"""Observation layer: per scan, per tracked plant, Plan-E leaves (points, midrib, tip, insertion z/azimuth).
Verifier for each scan is trained ONLY on hand labels of EARLIER (or, for P2, the other early) scans -> P4,P5 stay held out."""
import pickle, sys
from pathlib import Path
import numpy as np
import lm_data as L
import lm_nodes as N
import lm_tracks as T
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rfpipe as R
import leaf_learn as LL
import step5_leaf_instances as S5

TRAIN = {"P2": ["P2", "P3"], "P3": ["P2", "P3"], "P4": ["P2", "P3"], "P5": ["P2", "P3"]}   # hand-label scans used for each verifier


def verifier(st, extra=None):
    real = pickle.load(open(R.RESULTS / "_eval_cache" / "tip_samples.pkl", "rb"))["real"]
    Xs = [real[s][0][real[s][1] >= 0] for s in TRAIN[st]]; ys = [real[s][1][real[s][1] >= 0] for s in TRAIN[st]]
    if extra: Xs.append(extra[0]); ys.append(extra[1])
    return LL.fit_model(np.vstack(Xs), np.concatenate(ys), None, "rf")


def leaf_record(Lpts, ll, res, l, base_z, cfg):
    nodes = np.where(ll == l)[0]
    poly, length = S5.path_midrib(Lpts, nodes, res["seeds"][l], res["g"])
    sd = res["seeds"][l]
    root = Lpts[sd].mean(axis=0)
    c = np.asarray(res["cl"](np.array([root[2]]))[0]) if res.get("cl") is not None else root[:2]
    th = float(np.arctan2(root[1] - c[1], root[0] - c[0]))
    return dict(nodes=nodes, poly=np.asarray(poly), length=float(length), root=root, ins_z=float(root[2] - base_z),
                theta=th, tip=np.asarray(poly[-1]) if len(poly) else Lpts[nodes].mean(0))


def observe(st, selector_factory=None, tag="plain", force=False, per_track=None):
    f = L.CACHE / f"obs_{st}_{tag}.pkl"
    if per_track is None and f.exists() and not force:
        return pickle.load(open(f, "rb"))
    d = L.load(st); pts, cls = d["pts"], d["cls"]
    scans, master, seen, shifts, stats, rows = T.build()
    assign = N.plant_assign(st)
    cfg0 = dict(S5.CONFIG, method="D", tip_cand_persist=S5.CONFIG["tip_cand_persist"])
    sel = selector_factory(st) if selector_factory else (None if per_track is not None else LL.make_selector(verifier(st), 0.5))
    cfg = dict(cfg0, tip_selector=sel)
    kept = scans[st]["kept"]
    out = {}
    for ti in sorted(seen):
        if st not in seen[ti]: continue
        si = kept[seen[ti][st]]
        m = np.where(assign == si)[0]
        if len(m) < 800: continue
        P = pts[m]; stem = cls[m] == R.CLASS_STEM
        if per_track is not None: cfg = dict(cfg0, tip_selector=per_track(ti))
        try:
            res = S5.segment_plant(P, stem, cfg)
        except Exception as e:
            print("fail", st, ti, e); continue
        ll = res["ll"]; Lpts = res["L"]
        base_z = float(P[stem, 2].min()) if stem.any() else float(P[:, 2].min())
        leaves = []
        for l in range(int(ll.max()) + 1 if len(ll) and ll.max() >= 0 else 0):
            if (ll == l).sum() < 150: continue
            leaves.append(leaf_record(Lpts, ll, res, l, base_z, cfg))
        for k, lf in enumerate(leaves): lf["rank"] = k + 1; lf["gidx"] = m[res["L_idx"][lf["nodes"]]]
        out[ti] = dict(leaves=leaves, plant_idx=m, base=P[stem][:, :3].min(0) if stem.any() else P.min(0), base_z=base_z, res_lab=res["lab"])
    if per_track is None: pickle.dump(out, open(f, "wb"))
    return out


def observe_tracked(st, per_track):
    return observe(st, per_track=per_track)


if __name__ == "__main__":
    for st in L.SCANS:
        o = observe(st)
        print(st, "plants", len(o), "leaves/plant", [len(v["leaves"]) for v in o.values()], flush=True)
