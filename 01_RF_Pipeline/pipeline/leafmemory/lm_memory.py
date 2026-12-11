"""M5/M6 (memory-steered tip selection): remembered leaves of the previous date + the learned verifier decide the leaf tips.
score_i = p_verifier_i + W * memory_agreement_i ; keep if >= THR ; at most n_remembered + MAX_NEW leaves per plant."""
import pickle, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import lm_data as L
import lm_obs as O
import lm_tracks as T
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import leaf_learn as LL
import rfpipe as R

PARAMS = dict(W=0.30, THR=0.50, MAX_NEW=3, G0=0.03, G1=0.01, use_cap=True, use_prior=True)


def memory_of(obs_prev, min_pts=300, min_len=0.10):
    """remembered leaves per track; only confident ones (size and length) are remembered."""
    mem = {}
    for ti, o in obs_prev.items():
        mem[ti] = [lf for lf in o["leaves"] if len(lf["nodes"]) >= min_pts and lf["length"] >= min_len]
    return mem


def agreement(Pc, leaves, dt, prm):
    """0..1: how well candidate tip position fits a remembered leaf (its tip extended by growth, or near its midrib)."""
    if not leaves:
        return np.zeros(len(Pc))
    g = prm["G0"] + prm["G1"] * dt
    tips = np.array([lf["tip"] for lf in leaves])
    dt_ = np.linalg.norm(Pc[:, None] - tips[None], axis=2).min(1)
    samp = np.vstack([lf["poly"] for lf in leaves if len(lf["poly"])])
    dp = cKDTree(samp).query(Pc)[0]
    # leaves lengthen at the tip: allowed distance to the old tip grows with elapsed time (6 cm/day upper bound)
    near_tip = np.clip(1 - dt_ / (g + 0.04 * dt + 0.05), 0, 1)
    near_rib = np.clip(1 - dp / (g + 0.05), 0, 1)
    return np.maximum(near_tip, 0.7 * near_rib)


def make_mem_selector(model, mem_leaves, dt, prm, rec=None):
    def sel(ctx, cands):
        if not cands: return cands
        X = LL.tip_features(ctx, cands)
        p = model.predict_proba(X)[:, 1]
        Pc = np.array([ctx["L"][c[0]] for c in cands])
        a = agreement(Pc, mem_leaves, dt, prm) if (prm["use_prior"] and mem_leaves) else np.zeros(len(cands))
        s = p + prm["W"] * a
        keep = [i for i in range(len(cands)) if s[i] >= prm["THR"]]
        if prm["use_cap"] and mem_leaves:
            cap = int(len(mem_leaves) + prm["MAX_NEW"])
            if len(keep) > cap:
                keep = sorted(keep, key=lambda i: -s[i])[:cap]
        if not keep: keep = [int(np.argmax(s))]
        if rec is not None: rec.append((X, np.isin(np.arange(len(cands)), keep).astype(int), p, a))
        return [cands[i] for i in keep]
    return sel


def chain(prm=None, scans=("P2", "P3", "P4", "P5"), tag="mem", model_for=None, pseudo=False):
    prm = dict(PARAMS, **(prm or {}))
    obs = {}
    prev = None
    for st in scans:
        d = L.load(st)
        if prev is None:
            obs[st] = O.observe(st)             # first date: no memory
        else:
            mem = memory_of(obs[prev])
            dt = L.DAYS[st] - L.DAYS[prev]
            model = (model_for or O.verifier)(st)
            obs[st] = _observe_with_memory(st, mem, dt, model, prm, f"{tag}_{'_'.join(f'{k}{v}' for k,v in sorted(prm.items()))}")
        prev = st
    return obs


def _observe_with_memory(st, mem, dt, model, prm, key):
    f = L.CACHE / f"obs_{st}_{key}.pkl"
    if f.exists(): return pickle.load(open(f, "rb"))
    factory = None
    def selector_factory(_st): return None
    # build per plant selector: need track id -> patch observe to pass a per-track selector
    out = O.observe_tracked(st, lambda ti: make_mem_selector(model, mem.get(ti, []), dt, prm))
    pickle.dump(out, open(f, "wb")); return out
