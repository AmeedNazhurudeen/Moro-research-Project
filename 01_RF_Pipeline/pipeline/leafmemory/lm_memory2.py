"""LeafMemory v2: fair protocol + soft cap.
 - verifier for P2 and P3 trained on P2 hand labels only, so P3 becomes a fair (memory-tested) scan; P4/P5 as before (P2+P3).
 - memory keeps tips supported by remembered leaves; the leaf-count cap is SOFT: tips beyond cap need strong verifier evidence (p >= H)."""
import pickle, sys
from pathlib import Path
import numpy as np
import lm_data as L, lm_obs as O, lm_memory as M, lm_eval as V
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import leaf_learn as LL

O.TRAIN = {"P2": ["P2"], "P3": ["P2"], "P4": ["P2", "P3"], "P5": ["P2", "P3"]}
P2 = dict(W=0.30, THR=0.50, MAX_NEW=3, G0=0.03, G1=0.01, use_cap=True, use_prior=True, H=None)


def selector(model, mem_leaves, dt, prm, rec=None):
    def sel(ctx, cands):
        if not cands: return cands
        X = LL.tip_features(ctx, cands); p = model.predict_proba(X)[:, 1]
        Pc = np.array([ctx["L"][c[0]] for c in cands])
        a = M.agreement(Pc, mem_leaves, dt, prm) if (prm["use_prior"] and mem_leaves) else np.zeros(len(cands))
        s = p + prm["W"] * a
        keep = [i for i in range(len(cands)) if s[i] >= prm["THR"]]
        if prm["use_cap"] and mem_leaves:
            cap = int(len(mem_leaves) + prm["MAX_NEW"])
            if len(keep) > cap:
                order = sorted(keep, key=lambda i: -s[i])
                top = order[:cap]; rest = [i for i in order[cap:] if prm.get("H") is not None and p[i] >= prm["H"]]
                keep = top + rest
        if not keep: keep = [int(np.argmax(s))]
        return [cands[i] for i in keep]
    return sel


def plain(st):
    return O.observe(st, selector_factory=lambda s: LL.make_selector(O.verifier(s), 0.5), tag="v2plain")


def chain(prm=None, tag="v2", scans=("P2", "P3", "P4", "P5")):
    prm = dict(P2, **(prm or {})); key = tag + "_" + "_".join(f"{k}{v}" for k, v in sorted(prm.items()))
    obs = {}; prev = None
    for st in scans:
        if prev is None: obs[st] = plain(st)
        else:
            mem = M.memory_of(obs[prev]); dt = L.DAYS[st] - L.DAYS[prev]; model = O.verifier(st)
            f = L.CACHE / f"obs_{st}_{key}.pkl"
            if f.exists(): obs[st] = pickle.load(open(f, "rb"))
            else:
                obs[st] = O.observe_tracked(st, lambda ti: selector(model, mem.get(ti, []), dt, prm)); pickle.dump(obs[st], open(f, "wb"))
        prev = st
    return obs


def report(obs, name):
    out = {}
    for st in ("P3", "P4", "P5"):
        r = V.score_scan(st, V.full_labels(st, obs[st])); out[st] = r["mean_iou"]
    print(f"{name:34s}", {k: round(v, 3) for k, v in out.items()}, "mean", round(np.mean(list(out.values())), 3), flush=True)
    return out

if __name__ == "__main__":
    import time; t = time.time()
    report({s: plain(s) for s in L.SCANS}, "plain E (fair verifiers)"); print(time.time() - t)
